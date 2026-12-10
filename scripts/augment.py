"""Empirical joint-target augmentation for training context, never applied to demo B."""

import json
import numpy as np
from scipy import signal, optimize
from features import ROOT, SR, BANDS, audio, measure
from scipy.io import wavfile

SEED = 3029


def match(x, target):
    before = measure(x)
    gain = np.clip(
        np.array(target["ltas_relative_db"]) - before["ltas_relative_db"], -12, 12
    )
    freq = np.r_[0, BANDS, SR / 2]
    amp = 10 ** (np.r_[gain[0], gain, gain[-1]] / 20)
    taps = signal.firwin2(513, freq, amp, fs=SR)
    # Centered FIR with reflected edge padding, retaining every original frame.
    y = signal.fftconvolve(
        np.pad(x, ((256, 256), (0, 0)), mode="reflect"), taps[:, None], mode="valid"
    )

    def color(drive):
        z = np.tanh(drive * y) / drive
        mid = z.mean(axis=1)
        side = (z[:, 0] - z[:, 1]) / 2
        width = np.sqrt(
            10 ** (target["side_mid_db"] / 10)
            * max(np.mean(mid * mid), 1e-12)
            / max(np.mean(side * side), 1e-12)
        )
        width = float(np.clip(width, 0.05, 4))
        return np.stack([mid + width * side, mid - width * side], axis=1), width

    def crest_loss(drive):
        z, _ = color(drive)
        crest = 20 * np.log10(np.max(abs(z)) / np.sqrt(np.mean(z * z)))
        return (crest - target["crest_db"]) ** 2

    opt = optimize.minimize_scalar(crest_loss, bounds=(0.01, 10), method="bounded")
    y, width = color(opt.x)
    current = measure(y)
    gain_db = float(np.clip(target["lufs"] - current["lufs"], -18, 18))
    y *= 10 ** (gain_db / 20)
    # Quiet musical frames do not isolate a physical noise floor: do not fabricate tape noise.
    peak = float(abs(y).max())
    headroom = min(1, 0.98 / max(peak, 1e-12))
    y *= headroom
    after = measure(y)
    return y, {
        "target": target,
        "before": before,
        "after": after,
        "eq_gain_db": gain.tolist(),
        "width_multiplier": width,
        "saturation_drive": float(opt.x),
        "lufs_gain_db": gain_db,
        "anti_clip_gain": headroom,
        "noise_added": False,
        "noise_reason": "Quiet-frame proxy contains music; true noise-only floor unverified. Noise calibration remains pending.",
        "target_residual": {
            k: after[k] - target[k]
            for k in [
                "rolloff85_hz",
                "side_mid_db",
                "lufs",
                "crest_db",
                "short_range_db",
                "quiet10_dbfs",
            ]
        },
    }


def main():
    rows = json.loads((ROOT / "data/manifest.json").read_text())
    features = json.loads((ROOT / "data/production_features.json").read_text())["rows"]
    # Exclude master-ambiguous Bobb Trimble from strict calibration, retain measurements.
    old = [
        r
        for r in features
        if r["group"] == "D2_calibration"
        and r["id"] not in ["fma-010575", "fma-010577"]
    ]
    if len({r["artist_id"] for r in old}) < 3:
        raise ValueError("Need at least three independent old calibration artists")
    artists = sorted({r["artist_id"] for r in old})
    rng = np.random.default_rng(SEED)
    dest = ROOT / "data/pairs"
    dest.mkdir(exist_ok=True)
    report = []
    for row in rows:
        if row["group"] not in ["D1_train", "D1_heldout"]:
            continue
        # Explicit engineering crop, not a claimed verse/chorus section label.
        start = 40.0
        x = audio(ROOT / row["local_path"], start, 12)
        aid = int(rng.choice(artists))
        choices = [r for r in old if r["artist_id"] == aid]
        target = choices[int(rng.integers(len(choices)))]
        aged, detail = match(x, target["features"])
        clean = x.astype(np.float32)
        composite = clean.copy()
        composite[4 * SR : 8 * SR] = aged[4 * SR : 8 * SR].astype(np.float32)
        source = np.zeros_like(clean)
        source[4 * SR : 8 * SR] = composite[4 * SR : 8 * SR]
        for arm, data in [
            ("clean", clean),
            ("aged", composite),
            ("aged_source", source),
        ]:
            wavfile.write(dest / f"{row['id']}_{arm}.wav", SR, data)
        assert np.array_equal(clean[: 4 * SR], composite[: 4 * SR]) and np.array_equal(
            clean[8 * SR :], composite[8 * SR :]
        )
        detail.update(
            id=row["id"],
            group=row["group"],
            song_crop_start=start,
            seconds=12,
            preserve_seconds=[4, 8],
            target_id=target["id"],
            target_crop_start=target["start"],
            seed=SEED,
            generated_parts_untouched=True,
            chorus_label_verified=False,
        )
        report.append(detail)
        print(row["id"], "empirical target", target["id"], flush=True)
    (ROOT / "reports/augmentation.json").write_text(json.dumps(report, indent=2))
    print("pairs", len(report))


if __name__ == "__main__":
    main()
