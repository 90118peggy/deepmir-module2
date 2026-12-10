"""Repair official caption/lyric envelopes; preserve every prior cache and result."""

import importlib.util, time
from runtime import *
from transformers import AutoModel, AutoTokenizer
from acestep.constants import SFT_GEN_PROMPT, TASK_INSTRUCTIONS
from prepare_demo import LYRICS, CAPTION


def main():
    setup()
    start = time.time()
    dest = ROOT / "data/demo/official_text.pt"
    if dest.exists():
        raise FileExistsError(dest)
    spec = importlib.util.spec_from_file_location(
        "official_prompt_utils",
        UPSTREAM / "acestep/core/generation/handler/prompt_utils.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    helper = mod.PromptMixin()
    lyric = helper._format_lyrics(LYRICS, "en")
    instruction = helper._format_instruction(TASK_INSTRUCTIONS["repaint"])
    prompt = SFT_GEN_PROMPT.format(
        instruction,
        CAPTION,
        "- bpm: 160\n- timesignature: 4\n- keyscale: E major\n- duration: 24 seconds\n",
    )
    p = BASE / "checkpoints/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    model = AutoModel.from_pretrained(
        p, local_files_only=True, torch_dtype=DTYPE, attn_implementation="sdpa"
    ).eval()
    t = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
    l = tok(lyric, return_tensors="pt", truncation=True, max_length=2048)
    with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
        hs = model(t.input_ids).last_hidden_state
        lh = model.embed_tokens(l.input_ids)
    torch.save(
        {
            "text_hidden_states": hs.to(DTYPE),
            "text_attention_mask": t.attention_mask.to(DTYPE),
            "lyric_hidden_states": lh.to(DTYPE),
            "lyric_attention_mask": l.attention_mask.to(DTYPE),
        },
        dest,
    )
    write_json(
        ROOT / "reports/official_text_repair.json",
        {
            "official_prompt_helper_used": True,
            "prompt": prompt,
            "lyrics_envelope": lyric,
            "text_token_count": int(t.input_ids.shape[1]),
            "lyric_token_count": int(l.input_ids.shape[1]),
            "seconds": time.time() - start,
            "earlier_training_format_deviation": "60-step precheck used raw lyrics without official language/end markers and instruction without final colon. Original caches and adapters preserved; this run corrects inference only, not retrospectively training.",
            "formal_training_requires_rebuild": True,
            "no_lyric_words_changed": True,
        },
    )


if __name__ == "__main__":
    main()
