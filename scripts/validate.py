"""Validate source integrity, independent splits, actual tensors and preserved demo PCM."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from project_paths import ROOT, ORIGINAL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["prep", "complete"], default="prep")
    p.add_argument("--official-text", action="store_true")
    a = p.parse_args()
    checks = {}
    suffix = "_official" if a.official_text else ""
    rows = json.loads((ROOT / "data/manifest.json").read_text())
    assert len(rows) == 38
    for r in rows:
        f = ROOT / r["local_path"]
        receipt = json.loads(f.with_suffix(".receipt.json").read_text())
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest() == receipt["sha256"]
            and receipt["zip_crc_verified"]
        )
    checks["raw_audio_files_sha256_verified"] = len(rows)
    for group1, group2 in [
        ("D1_train", "D1_heldout"),
        ("D2_calibration", "D2_heldout"),
    ]:
        assert not {r["artist_id"] for r in rows if r["group"] == group1} & {
            r["artist_id"] for r in rows if r["group"] == group2
        }
    checks["artist_disjoint_splits"] = True
    clips = json.loads((ROOT / "data/precheck_ten.json").read_text())
    assert len(clips) == 10 and len({r["id"] for r in clips}) == 10
    assert all(r["source_asr_agreement"] == 1 for r in clips)
    checks["ten_distinct_lyric_agreement_clips"] = True
    for r in clips:
        sr, clean = wavfile.read(ROOT / "data/selected_pairs" / f"{r['id']}_clean.wav")
        sr2, aged = wavfile.read(ROOT / "data/selected_pairs" / f"{r['id']}_aged.wav")
        assert sr == sr2 == 48000 and clean.shape == aged.shape == (576000, 2)
        assert np.array_equal(clean[:192000], aged[:192000]) and np.array_equal(
            clean[384000:], aged[384000:]
        )
        assert not np.array_equal(clean[192000:384000], aged[192000:384000])
        assert np.max(abs(aged[192000:384000])) < 1
    checks["composite_targets_only_change_protected_interval"] = True
    contracts = json.loads((ROOT / "reports/decoder_contracts.json").read_text())
    assert len(contracts) == 20
    assert all(
        r["mask_1_0_1"]
        and r["source_A_is_silence"]
        and r["source_B_equals_composite_target_B"]
        for r in contracts
    )
    checks["twenty_prepared_decoder_contracts"] = True
    original = ORIGINAL
    assert (
        hashlib.sha256(original.read_bytes()).hexdigest()
        == "59c1a62f0b2e6f9313670d0aaf77c75f889dee73fa53a74f17dfe826401bb7a8"
    )
    checks["original_deepmir_file_unchanged"] = True
    if a.stage == "complete":
        for arm, name in [
            ("clean", "DeepMIR-01-clean-LoRA-24s.wav"),
            ("aged", "DeepMIR-02-era-LoRA-24s.wav"),
        ]:
            r = json.loads(
                (ROOT / f"outputs/lora_{arm}_60steps/training.json").read_text()
            )
            assert r["diagnostic_loss_decreased"] and r["steps"] == 60
            g = json.loads(
                (ROOT / f"outputs/demo_{arm}{suffix}/generation.json").read_text()
            )
            assert g["LoRA_loaded"] and g["final_B_latents_equal"]
            sr, base = wavfile.read(original)
            s, y = wavfile.read(
                ROOT
                / "outputs"
                / (
                    name.replace(".wav", "-official-text.wav")
                    if a.official_text
                    else name
                )
            )
            assert s == sr and base.shape == y.shape and y.dtype == base.dtype
            assert np.array_equal(y[529200:], base[529200:])
            assert not np.array_equal(y[:529200], base[:529200])
            assert not np.any((y[:529200] == 32767) | (y[:529200] == -32768))
            checks[arm + "_trained_rendered_B_bit_exact"] = True
    report = {
        "stage": a.stage,
        "checks": checks,
        "passed": True,
        "formal_goal_passed": False,
        "official_inference_text": a.official_text,
        "training_text_format_deviation": True,
        "not_claimed": [
            "formal era classifier success",
            "noise-only calibration",
            "ground-truth word timestamps",
            "hard MIDI fidelity",
            "style or naturalness improvement",
            "full-scale 1000-song LoRA training",
        ],
    }
    (ROOT / "reports" / f"validation_{a.stage}{suffix}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
