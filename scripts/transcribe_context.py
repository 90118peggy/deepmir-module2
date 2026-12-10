"""Use 30 seconds of context and retain timed ASR drafts for source-lyric checking."""

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dependencies"))
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from features import audio


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p = ROOT / "data/models/whisper-base.en"
    proc = WhisperProcessor.from_pretrained(p, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        p, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    rows = json.loads((ROOT / "data/candidates.json").read_text())
    out = []
    for row in rows:
        if not row["group"].startswith("D1"):
            continue
        x = (
            audio(ROOT / row["local_path"], 30, 30, 16000)
            .mean(axis=1)
            .astype("float32")
        )
        inputs = proc(
            x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        with torch.inference_mode():
            result = model.generate(
                **inputs,
                max_new_tokens=220,
                return_timestamps=True,
                return_token_timestamps=True,
                return_dict_in_generate=True,
            )
        ids = result["sequences"][0]
        times = result["token_timestamps"][0]
        tokens = [
            {
                "text": proc.tokenizer.decode([int(i)]),
                "time": float(t) + 30,
                "id": int(i),
            }
            for i, t in zip(ids, times)
            if int(i) < proc.tokenizer.eos_token_id
        ]
        parts = [
            "".join(t["text"] for t in tokens if a <= t["time"] < b).strip()
            for a, b in [(40, 44), (48, 52)]
        ]
        out.append(
            {
                "id": row["id"],
                "tokens": tokens,
                "asr_draft": parts,
                "full_context_text": proc.batch_decode(
                    result["sequences"], skip_special_tokens=True
                )[0],
                "lyrics_verified": False,
                "model_revision": "911407f4214e0e1d82085af863093ec0b66f9cd6",
            }
        )
        print(row["id"], parts, flush=True)
    (ROOT / "data/asr_context.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
