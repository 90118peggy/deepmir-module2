"""Create correctly formatted future-training caches without altering the 60-step pilot."""

import gc, importlib.util, time
from runtime import *
from transformers import AutoModel, AutoTokenizer
from acestep.constants import SFT_GEN_PROMPT, TASK_INSTRUCTIONS
from acestep.models.base.modeling_acestep_v15_base import (
    AceStepConditionGenerationModel,
)


def main():
    setup()
    start = time.time()
    out = ROOT / "data/train_cache_official"
    out.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location(
        "official_prompt_utils",
        UPSTREAM / "acestep/core/generation/handler/prompt_utils.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    helper = mod.PromptMixin()
    rows = json.loads((ROOT / "data/precheck_ten.json").read_text())
    p = BASE / "checkpoints/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        p, local_files_only=True, torch_dtype=DTYPE, attn_implementation="sdpa"
    ).eval()
    for row in rows:
        caption = "Contemporary English vocal pop and rock, expressive natural lead singing, drums, bass and guitars, clear detailed studio production."
        prompt = SFT_GEN_PROMPT.format(
            helper._format_instruction(TASK_INSTRUCTIONS["repaint"]),
            caption,
            "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: 12 seconds\n",
        )
        lyric = helper._format_lyrics(row["lyrics"], "en")
        t = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
        l = tok(lyric, return_tensors="pt", truncation=True, max_length=2048)
        with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
            hs = encoder(t.input_ids).last_hidden_state
            lh = encoder.embed_tokens(l.input_ids)
        torch.save(
            {
                "text_hidden_states": hs.to(DTYPE),
                "text_attention_mask": t.attention_mask.to(DTYPE),
                "lyric_hidden_states": lh.to(DTYPE),
                "lyric_attention_mask": l.attention_mask.to(DTYPE),
            },
            out / f"{row['id']}_text.pt",
        )
    del encoder
    gc.collect()
    model = AceStepConditionGenerationModel.from_pretrained(
        str(BASE / "checkpoints/acestep-v15-base"),
        local_files_only=True,
        torch_dtype=DTYPE,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    checks = []
    for row in rows:
        text = torch.load(out / f"{row['id']}_text.pt", weights_only=True)
        with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
            hs, am = model.encoder(
                **text,
                refer_audio_acoustic_hidden_states_packed=torch.zeros(
                    1, 1, 64, dtype=DTYPE
                ),
                refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
            )
        for arm in ["clean", "aged"]:
            b = torch.load(
                ROOT / "data/train_cache" / f"{row['id']}_{arm}_batch.pt",
                weights_only=True,
            )
            b["encoder_hidden_states"] = hs.to(DTYPE)
            b["encoder_attention_mask"] = am.to(DTYPE)
            assert torch.equal(
                b["context_latents"][:, 100:200, :64], b["target_latents"][:, 100:200]
            )
            torch.save(b, out / f"{row['id']}_{arm}_batch.pt")
            checks.append(
                {
                    "id": row["id"],
                    "arm": arm,
                    "official_format": True,
                    "source_and_mask_unchanged": True,
                }
            )
    write_json(
        ROOT / "reports/training_condition_repair.json",
        {
            "prepared": len(checks),
            "trained_with_this_cache": False,
            "checks": checks,
            "seconds": time.time() - start,
            "reason_not_formal": "Rights/year/alignment/era-classifier gates unresolved; 60-step previous adapters were not retrained with this corrected cache.",
        },
    )


if __name__ == "__main__":
    main()
