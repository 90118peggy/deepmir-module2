"""Encode the original 12 s melody guide and fixed Code Monkey B for a matched demo."""

import gc, time
from runtime import *
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from diffusers.models import AutoencoderOobleck
from transformers import AutoModel, AutoTokenizer
from acestep.constants import SFT_GEN_PROMPT, TASK_INSTRUCTIONS

LYRICS = "[Verse]\nI left the desk light on\nThe blue screen hums, but I can't sleep\nYou lean in close, then leave\nHere we go"
CAPTION = "Original English R&B lead with expressive natural singing, syncopated phrasing, sustained phrase endings, intimate delivery, steady indie pop drums, bass and electric guitar, contemporary detailed studio production. 160 BPM, E major. Sing only the supplied English lyrics in the first 12 seconds."


def main():
    setup()
    start = time.time()
    out = ROOT / "data/demo"
    out.mkdir(exist_ok=True)
    sr, pcm = wavfile.read(ORIGINAL)
    assert sr == 44100 and pcm.shape == (1058400, 2) and pcm.dtype == np.int16
    split = 529200
    assert (
        hashlib.sha256(pcm[split:].tobytes()).hexdigest()
        == "41f48e2e0c6c5bdbf38bc6c1a879e69362c9843688785983fdcfaddd511f25b4"
    )
    gs, guide = wavfile.read(GUIDE)
    assert gs == 44100 and len(guide) == split
    guide = (
        guide.astype(float) / (32768 if guide.dtype == np.int16 else 1)
        if np.issubdtype(guide.dtype, np.integer)
        else guide.astype(float)
    )
    # Preserve correct integer scaling before casting.
    if np.max(abs(guide)) > 1:
        raise ValueError("guide normalization invalid")
    if guide.ndim == 1:
        guide = np.repeat(guide[:, None], 2, axis=1)
    source = np.zeros((24 * SR, 2), dtype=np.float32)
    source[12 * SR :] = resample_poly(
        pcm[split:].astype(float) / 32768, 160, 147, axis=0
    ).astype(np.float32)
    guided = np.zeros_like(source)
    guided[: 12 * SR] = resample_poly(guide, 160, 147, axis=0).astype(np.float32)
    vae = (
        AutoencoderOobleck.from_pretrained(
            str(BASE / "checkpoints/vae"), local_files_only=True
        )
        .float()
        .eval()
    )
    for name, wave in [("B_source", source), ("melody_guide", guided)]:
        torch.manual_seed(SEED)
        with torch.inference_mode():
            latent = (
                vae.encode(torch.from_numpy(wave.T.copy()).unsqueeze(0))
                .latent_dist.sample()
                .transpose(1, 2)
                .to(DTYPE)
            )
        assert latent.shape == (1, 600, 64)
        torch.save(latent, out / (name + "_latents.pt"))
        print("encoded", name, flush=True)
    del vae
    gc.collect()
    p = BASE / "checkpoints/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    model = AutoModel.from_pretrained(
        p, local_files_only=True, torch_dtype=DTYPE, attn_implementation="sdpa"
    ).eval()
    prompt = SFT_GEN_PROMPT.format(
        TASK_INSTRUCTIONS["repaint"],
        CAPTION,
        "- bpm: 160\n- timesignature: 4\n- keyscale: E major\n- duration: 24 seconds\n",
    )
    t = tok(
        prompt,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    )
    l = tok(
        LYRICS,
        padding="max_length",
        max_length=128,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
        hs = model(t.input_ids).last_hidden_state.to(DTYPE)
        lh = model.embed_tokens(l.input_ids).to(DTYPE)
    torch.save(
        {
            "text_hidden_states": hs,
            "text_attention_mask": t.attention_mask.to(DTYPE),
            "lyric_hidden_states": lh,
            "lyric_attention_mask": l.attention_mask.to(DTYPE),
        },
        out / "text.pt",
    )
    write_json(
        out / "config.json",
        {
            "original": str(ORIGINAL),
            "original_sha256": sha(ORIGINAL),
            "guide_library_id": "libfile_fde3_f-5f1862b62c808191aedd0cc3d862d7dd_5657c56e7f288191abb00c431dd23c9e",
            "guide_sha256": sha(GUIDE),
            "caption": CAPTION,
            "lyrics": LYRICS,
            "A_seconds": [0, 12],
            "B_seconds": [12, 24],
            "model_sample_rate": 48000,
            "delivery_sample_rate": 44100,
            "seed": SEED,
            "cover_strength": 0.85,
            "steps": 50,
            "guidance": 7,
            "repaint_injection_ratio": 1,
            "crossfade": 0,
            "scope": "experimental cover-guide + repaint LoRA, not a hard MIDI lock or final quality validation",
            "elapsed_seconds": time.time() - start,
            "peak_rss_mb": rss(),
        },
    )


if __name__ == "__main__":
    main()
