"""Matched separator/ASR/pitch screening; no waveform alignment or correction."""

import argparse, json, subprocess, re, sys, os
from pathlib import Path
from project_paths import ROOT, ORIGINAL, GUIDE

sys.path.insert(0, str(ROOT / "dependencies"))
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, fftconvolve
from features import measure

TARGET = "I left the desk light on The blue screen hums but I can't sleep You lean in close then leave Here we go"


def f0(x):
    out = []
    w = np.hanning(640)
    for start in range(0, len(x) - 640 + 1, 160):
        y = x[start : start + 640]
        y = (y - y.mean()) * w
        c = fftconvolve(y, y[::-1], mode="full")[639:]
        c /= max(c[0], 1e-12)
        p = 16 + np.argmax(c[16:229])
        out.append(
            16000 / p if c[p] > 0.65 and np.sqrt(np.mean(y * y)) > 0.006 else np.nan
        )
    return np.array(out)


def wer(ref, hyp):
    words = lambda t: re.findall(r"[a-z]+(?:'[a-z]+)*", t.lower())
    a = words(ref)
    b = words(hyp)
    d = np.zeros((len(a) + 1, len(b) + 1), int)
    d[:, 0] = range(len(a) + 1)
    d[0] = range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
                d[i - 1, j - 1] + (a[i - 1] != b[j - 1]),
            )
    return {
        "reference_words": len(a),
        "asr_words": len(b),
        "edit_distance": int(d[-1, -1]),
        "WER_proxy": float(d[-1, -1] / len(a)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["original", "clean", "aged"], required=True)
    p.add_argument("--official-text", action="store_true")
    a = p.parse_args()
    suffix = "_official" if a.official_text else ""
    source = (
        ORIGINAL
        if a.arm == "original"
        else ROOT
        / "outputs"
        / (
            "DeepMIR-01-clean-LoRA-24s.wav"
            if a.arm == "clean"
            else "DeepMIR-02-era-LoRA-24s.wav"
        )
    )
    if a.official_text and a.arm != "original":
        source = source.with_name(source.stem + "-official-text.wav")
    sr, x = wavfile.read(source)
    x = x[: 12 * sr]
    out = ROOT / "data/listening_A" / f"{a.arm}{suffix}_A.wav"
    out.parent.mkdir(exist_ok=True)
    wavfile.write(out, sr, x)
    vocals = ROOT / "data/stems/htdemucs" / f"{a.arm}{suffix}_A" / "vocals.wav"
    if not vocals.exists():
        env = os.environ.copy()
        env.update(
            TORCH_HOME=str(ROOT / "data/torchhub"),
            PYTHONPATH=str(ROOT / "dependencies"),
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "demucs",
                "-n",
                "htdemucs",
                "-d",
                "cpu",
                "--two-stems",
                "vocals",
                "--shifts",
                "0",
                "--segment",
                "4",
                "--float32",
                "--clip-mode",
                "rescale",
                "-o",
                str(ROOT / "data/stems"),
                str(out),
            ],
            env=env,
            check=True,
        )
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    torch.set_num_threads(2)
    proc = WhisperProcessor.from_pretrained(
        ROOT / "data/models/whisper-base.en", local_files_only=True
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        ROOT / "data/models/whisper-base.en",
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    vsr, v = wavfile.read(vocals)
    v = resample_poly(v.mean(1), 16000, vsr)
    inp = proc(v, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    with torch.inference_mode():
        r = model.generate(**inp, max_new_tokens=120, return_timestamps=True)
    text = proc.batch_decode(r, skip_special_tokens=True)[0]
    pitch = f0(v)
    gsr, g = wavfile.read(GUIDE)
    gp = f0(resample_poly(g.astype(float).mean(1) / 32768, 16000, gsr))
    n = min(len(gp), len(pitch))
    valid = np.isfinite(gp[:n]) & np.isfinite(pitch[:n])
    err = 1200 * np.log2(pitch[:n][valid] / gp[:n][valid])
    report = {
        "arm": a.arm,
        "official_text": a.official_text,
        "target_lyrics": TARGET,
        "ASR_of_same_demucs_vocals": text,
        "lyrics_diagnostic": wer(TARGET, text),
        "not_ground_truth": "ASR on separated music can hallucinate or omit words. Failure screen only.",
        "pitch_same_timestamp_proxy": {
            "frame_hop_seconds": 0.01,
            "valid_overlap_frames": int(valid.sum()),
            "guide_voiced_frames": int(np.isfinite(gp).sum()),
            "median_absolute_cents": float(np.median(abs(err))) if len(err) else None,
            "fraction_within_100_cents": (
                float(np.mean(abs(err) <= 100)) if len(err) else None
            ),
            "not_ground_truth": "simple autocorrelation; octave errors and accompaniment leakage possible; no DTW, shifting or transposition",
        },
        "A_features": measure(resample_poly(x.astype(float) / 32768, 160, 147, axis=0)),
        "subjective_listening_performed": False,
        "naturalness_improvement_verified": False,
        "musical_or_vocal_latency_verified": False,
    }
    (ROOT / "reports" / f"analysis_{a.arm}{suffix}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(json.dumps({k: v for k, v in report.items() if k != "A_features"}, indent=2))


if __name__ == "__main__":
    main()
