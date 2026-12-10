"""Build real clean/composite VAE targets, repaint text, and 1/0/1 decoder contexts."""

import argparse, gc, time
from runtime import *
import numpy as np
from scipy.io import wavfile
from augment import match
from features import audio


def wave_pairs():
    rows = {r["id"]: r for r in json.loads((ROOT / "data/candidates.json").read_text())}
    selected = json.loads((ROOT / "data/selected_clips.json").read_text())
    if len(selected) < 10:
        raise ValueError(f"Only {len(selected)} lyric-agreement clips; need ten")
    selected = selected[:10]
    write_json(ROOT / "data/precheck_ten.json", selected)
    feat = json.loads((ROOT / "data/production_features.json").read_text())["rows"]
    old = [
        r
        for r in feat
        if r["group"] == "D2_calibration"
        and r["id"] not in ["fma-010575", "fma-010577"]
    ]
    artists = sorted({r["artist_id"] for r in old})
    rng = np.random.default_rng(SEED)
    out = ROOT / "data/selected_pairs"
    out.mkdir(exist_ok=True)
    reports = []
    for row in selected:
        tid = row["id"]
        x = audio(ROOT / rows[tid]["local_path"], row["song_crop_start"], 12).astype(
            np.float32
        )
        aid = int(rng.choice(artists))
        choices = [r for r in old if r["artist_id"] == aid]
        target = choices[int(rng.integers(len(choices)))]
        transformed, detail = match(
            x[4 * SR : 8 * SR].astype(float), target["features"]
        )
        composite = x.copy()
        composite[4 * SR : 8 * SR] = transformed.astype(np.float32)
        assert np.array_equal(x[: 4 * SR], composite[: 4 * SR]) and np.array_equal(
            x[8 * SR :], composite[8 * SR :]
        )
        for arm, y in [("clean", x), ("aged", composite)]:
            wavfile.write(out / f"{tid}_{arm}.wav", SR, y)
        detail.update(
            id=tid,
            source_start=row["song_crop_start"],
            target_id=target["id"],
            generated_audio_unchanged=True,
            measured_scope="actual four-second transformed protected interval",
        )
        reports.append(detail)
    write_json(ROOT / "reports/augmentation_selected.json", reports)


def vae_stage():
    from diffusers.models import AutoencoderOobleck

    vae = (
        AutoencoderOobleck.from_pretrained(
            str(BASE / "checkpoints/vae"), local_files_only=True
        )
        .float()
        .eval()
    )
    out = ROOT / "data/train_cache"
    out.mkdir(exist_ok=True)
    rows = json.loads((ROOT / "data/precheck_ten.json").read_text())
    for i, row in enumerate(rows):
        for arm in ["clean", "aged"]:
            sr, x = wavfile.read(
                ROOT / "data/selected_pairs" / f"{row['id']}_{arm}.wav"
            )
            assert sr == SR
            torch.manual_seed(SEED + i)
            inp = torch.from_numpy(x.T.copy()).unsqueeze(0)
            with torch.inference_mode():
                latent = vae.encode(inp).latent_dist.sample().transpose(1, 2).to(DTYPE)
            assert latent.shape == (1, 300, 64)
            torch.save(latent, out / f"{row['id']}_{arm}_latent.pt")
        print("vae", row["id"], flush=True)


def text_stage():
    from transformers import AutoModel, AutoTokenizer
    from acestep.constants import SFT_GEN_PROMPT, TASK_INSTRUCTIONS

    p = BASE / "checkpoints/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        p, local_files_only=True, torch_dtype=DTYPE, attn_implementation="sdpa"
    ).eval()
    rows = json.loads((ROOT / "data/precheck_ten.json").read_text())
    notes = []
    for row in rows:
        caption = "Contemporary English vocal pop and rock, expressive natural lead singing, drums, bass and guitars, clear detailed studio production."
        prompt = SFT_GEN_PROMPT.format(
            TASK_INSTRUCTIONS["repaint"],
            caption,
            "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: 12 seconds\n",
        )
        t = tok(
            prompt,
            padding="max_length",
            max_length=256,
            truncation=True,
            return_tensors="pt",
        )
        l = tok(
            row["lyrics"],
            padding="max_length",
            max_length=128,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
            text = encoder(t.input_ids).last_hidden_state.to(DTYPE)
            lyrics = encoder.embed_tokens(l.input_ids).to(DTYPE)
        torch.save(
            {
                "text_hidden_states": text,
                "text_attention_mask": t.attention_mask.to(DTYPE),
                "lyric_hidden_states": lyrics,
                "lyric_attention_mask": l.attention_mask.to(DTYPE),
            },
            ROOT / "data/train_cache" / f"{row['id']}_text.pt",
        )
        notes.append(
            {
                "id": row["id"],
                "caption": caption,
                "prompt": prompt,
                "lyrics": row["lyrics"],
                "identity_prompt": False,
            }
        )
    write_json(ROOT / "reports/text_conditioning.json", notes)


def condition_stage():
    from acestep.models.base.modeling_acestep_v15_base import (
        AceStepConditionGenerationModel,
    )

    model = AceStepConditionGenerationModel.from_pretrained(
        str(BASE / "checkpoints/acestep-v15-base"),
        local_files_only=True,
        torch_dtype=DTYPE,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    silence = torch.load(SILENCE, weights_only=True).transpose(1, 2).to(DTYPE)[:, :300]
    reports = []
    for row in json.loads((ROOT / "data/precheck_ten.json").read_text()):
        tid = row["id"]
        text = torch.load(
            ROOT / "data/train_cache" / f"{tid}_text.pt", weights_only=True
        )
        with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
            hs, am = model.encoder(
                **text,
                refer_audio_acoustic_hidden_states_packed=torch.zeros(
                    1, 1, 64, dtype=DTYPE
                ),
                refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
            )
        for arm in ["clean", "aged"]:
            target = torch.load(
                ROOT / "data/train_cache" / f"{tid}_{arm}_latent.pt", weights_only=True
            )
            source = silence.clone()
            source[:, 100:200] = target[:, 100:200]
            mask = torch.ones_like(target)
            mask[:, 100:200] = 0
            context = torch.cat([source, mask], dim=-1)
            assert (
                torch.equal(source[:, 100:200], target[:, 100:200])
                and torch.equal(source[:, :100], silence[:, :100])
                and torch.equal(source[:, 200:], silence[:, 200:])
            )
            torch.save(
                {
                    "target_latents": target,
                    "attention_mask": torch.ones(1, 300, dtype=DTYPE),
                    "encoder_hidden_states": hs.to(DTYPE),
                    "encoder_attention_mask": am.to(DTYPE),
                    "context_latents": context,
                },
                ROOT / "data/train_cache" / f"{tid}_{arm}_batch.pt",
            )
            reports.append(
                {
                    "id": tid,
                    "arm": arm,
                    "context_shape": list(context.shape),
                    "mask_1_0_1": True,
                    "source_A_is_silence": True,
                    "source_B_equals_composite_target_B": True,
                    "instruction": "repaint",
                    "target": (
                        "modern / aged / modern"
                        if arm == "aged"
                        else "modern / modern / modern"
                    ),
                }
            )
    write_json(ROOT / "reports/decoder_contracts.json", reports)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["wave", "vae", "text", "condition"])
    a = p.parse_args()
    setup()
    t = time.time()
    {
        "wave": wave_pairs,
        "vae": vae_stage,
        "text": text_stage,
        "condition": condition_stage,
    }[a.stage]()
    write_json(
        ROOT / "reports" / f"prepare_{a.stage}.json",
        {"seconds": time.time() - t, "peak_rss_mb": rss(), "torch": torch.__version__},
    )
    print("complete", a.stage, flush=True)


if __name__ == "__main__":
    main()
