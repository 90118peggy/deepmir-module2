"""Production measurements without rescaling, normalization, or silent padding."""

import json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dependencies"))
import pyloudnorm as pyln

BANDS = 1000 * 2.0 ** (np.arange(-15, 14) / 3)
SR = 48000


def audio(path, start=0.0, duration=None, sr=SR):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-ar", str(sr), "-ac", "2", "-f", "f32le", "pipe:1"]
    return (
        np.frombuffer(subprocess.check_output(cmd), dtype="<f4")
        .reshape(-1, 2)
        .astype(np.float64)
    )


def duration(path):
    return float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ]
        )
    )


def measure(x, sr=SR):
    if len(x) < sr:
        raise ValueError("Clip shorter than one second")
    # Sum stereo channel power; mono averaging would erase anti-phase energy.
    f, _, z = signal.stft(
        x, fs=sr, nperseg=4096, noverlap=2048, axis=0, boundary=None, padded=False
    )
    power = np.mean(np.abs(z) ** 2, axis=(1, 2))
    total = power.sum()
    bands = np.array(
        [power[(f >= b / 2 ** (1 / 6)) & (f < b * 2 ** (1 / 6))].sum() for b in BANDS]
    )
    ltas = 10 * np.log10(np.maximum(bands / total, 1e-12))
    mid = x.mean(axis=1)
    side = (x[:, 0] - x[:, 1]) / 2
    rms = np.sqrt(np.mean(x * x))
    peak = np.max(abs(x))
    frames = x[: len(x) // (sr // 10) * (sr // 10)].reshape(-1, sr // 10, 2)
    levels = 10 * np.log10(np.maximum(np.mean(frames * frames, axis=(1, 2)), 1e-12))
    return {
        "ltas_relative_db": ltas.tolist(),
        "rolloff85_hz": float(f[np.searchsorted(np.cumsum(power), 0.85 * total)]),
        "side_mid_db": float(
            10
            * np.log10(
                max(np.mean(side * side), 1e-12) / max(np.mean(mid * mid), 1e-12)
            )
        ),
        "lufs": float(pyln.Meter(sr).integrated_loudness(x)),
        "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
        "crest_db": float(20 * np.log10(max(peak, 1e-12) / max(rms, 1e-12))),
        "short_range_db": float(np.percentile(levels, 95) - np.percentile(levels, 10)),
        "quiet10_dbfs": float(np.percentile(levels, 10)),
        "peak": float(peak),
        "clipped_sample_count": int((abs(x) >= 1).sum()),
    }


def main():
    rows = json.loads((ROOT / "data/candidates.json").read_text())
    result = []
    for r in rows:
        path = ROOT / r["local_path"]
        if not path.exists():
            continue
        sec = duration(path)
        # 12 second non-overlapping interior clips; song-level grouping retained.
        starts = [round(min(max(sec * f, 0), sec - 12), 3) for f in [0.10, 0.45, 0.75]]
        if len(set(starts)) != 3:
            raise ValueError("Song too short")
        for start in starts:
            result.append(
                {
                    "id": r["id"],
                    "artist_id": r["artist_id"],
                    "group": r["group"],
                    "year": r["year"],
                    "start": start,
                    "duration": 12.0,
                    "features": measure(audio(path, start, 12.0)),
                }
            )
        r["decoded_duration_seconds"] = sec
        r["full_song_duration_matches_metadata"] = (
            abs(sec - r["metadata_duration_seconds"]) < 3
        )
        r["audio_verified"] = True
        print(r["id"], round(sec, 2), "decoded", flush=True)
    (ROOT / "data/manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )
    (ROOT / "data/production_features.json").write_text(
        json.dumps(
            {
                "sample_rate": SR,
                "bands_hz": BANDS.tolist(),
                "window_seconds": 12,
                "quiet10_definition": "10th percentile 100 ms frame RMS; musical low-energy proxy, not isolated tape noise",
                "rows": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
