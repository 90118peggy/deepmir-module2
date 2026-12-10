"""Keep raw decoder output; replace B with original PCM only in listening deliverables."""

import argparse, time
from runtime import *
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from diffusers.models import AutoencoderOobleck
from features import measure


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["clean", "aged"], required=True)
    p.add_argument("--official-text", action="store_true")
    p.add_argument("--adapter-official", action="store_true")
    a = p.parse_args()
    setup()
    start = time.time()
    out = (
        ROOT
        / "outputs"
        / (
            f"demo_{a.arm}"
            + (
                "_official_trained"
                if a.adapter_official
                else "_official" if a.official_text else ""
            )
        )
    )
    vae = (
        AutoencoderOobleck.from_pretrained(
            str(BASE / "checkpoints/vae"), local_files_only=True
        )
        .float()
        .eval()
    )
    latent = (
        torch.load(out / "generated_latents.pt", weights_only=True)
        .float()
        .transpose(1, 2)
    )
    with torch.inference_mode():
        raw = vae.decode(latent).sample[0].T.cpu().numpy()
    assert raw.shape == (24 * SR, 2) and np.isfinite(raw).all()
    wavfile.write(out / "raw_decoder_float_48k.wav", SR, raw)
    sr, original = wavfile.read(ORIGINAL)
    split = 12 * sr
    # Only A is resampled. B is copied as int16 bytes, with no crossfade or normalization.
    lead = resample_poly(raw[: 12 * SR], 147, 160, axis=0)
    assert len(lead) == split
    peak = float(abs(lead).max())
    gain = min(1.0, (0.98 / max(peak, 1e-12)))
    lead *= gain
    pcm = np.rint(lead * 32768).astype(np.int16)
    result = np.concatenate([pcm, original[split:]], axis=0)
    delivered = (
        ROOT
        / "outputs"
        / (
            (
                "DeepMIR-01-clean-LoRA-24s.wav"
                if a.arm == "clean"
                else "DeepMIR-02-era-LoRA-24s.wav"
            ).replace(
                ".wav",
                "-official-trained.wav" if a.adapter_official else "-official-text.wav",
            )
            if a.official_text
            else (
                "DeepMIR-01-clean-LoRA-24s.wav"
                if a.arm == "clean"
                else "DeepMIR-02-era-LoRA-24s.wav"
            )
        )
    )
    if delivered.exists():
        raise FileExistsError(delivered)
    wavfile.write(delivered, sr, result)
    Bhash = hashlib.sha256(result[split:].tobytes()).hexdigest()
    assert Bhash == "41f48e2e0c6c5bdbf38bc6c1a879e69362c9843688785983fdcfaddd511f25b4"
    assert np.array_equal(result[split:], original[split:])
    ref_B = resample_poly(original[split:].astype(float) / 32768, 160, 147, axis=0)
    raw_B = raw[12 * SR :]
    diff = raw_B - ref_B

    def rmsdb(x):
        return float(20 * np.log10(max(np.sqrt(np.mean(x.astype(float) ** 2)), 1e-12)))

    jump = {
        str(ms): rmsdb(result[split : split + int(ms * sr / 1000)] / 32768)
        - rmsdb(result[split - int(ms * sr / 1000) : split] / 32768)
        for ms in [100, 500]
    }
    report = {
        "arm": a.arm,
        "deliverable": str(delivered),
        "sample_rate": sr,
        "channels": 2,
        "frames": len(result),
        "seconds": len(result) / sr,
        "A_has_changed": not np.array_equal(pcm, original[:split]),
        "A_peak_before_gain": peak,
        "A_only_anti_clip_gain": gain,
        "A_clipped_samples": int(np.sum((pcm == 32767) | (pcm == -32768))),
        "B_equal_samplewise": True,
        "B_pcm_sha256": Bhash,
        "B_baseline_clipped_samples": int(
            np.sum((original[split:] == 32767) | (original[split:] == -32768))
        ),
        "raw_decoder_B": {
            "sample_rate": SR,
            "rms_error": float(np.sqrt(np.mean(diff**2))),
            "correlation": float(np.corrcoef(ref_B.ravel(), raw_B.ravel())[0, 1]),
            "samplewise_equal": bool(np.array_equal(ref_B, raw_B)),
        },
        "seam_B_minus_A_rms_db": jump,
        "seam_note": "numeric loudness jump only, not a perceptual verdict",
        "global_normalization": False,
        "crossfade": False,
        "B_resampled_for_delivery": False,
        "A_model_delay_compensation_seconds": 0,
        "musical_or_vocal_latency_measured": False,
        "elapsed_seconds": time.time() - start,
        "peak_rss_mb": rss(),
        "raw_sha256": sha(out / "raw_decoder_float_48k.wav"),
        "output_sha256": sha(delivered),
    }
    write_json(out / "pcm_validation.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
