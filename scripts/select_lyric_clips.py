"""Find 12 s crops with independently transcribed words agreeing with official lyrics."""

import json, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dependencies"))
import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from features import audio, duration


def align_words(reference, tokens):
    text = ""
    times = []
    for t in tokens:
        text += t["text"]
        times.extend([t["time"]] * len(t["text"]))
    norm = lambda s: "".join(
        c
        for c in unicodedata.normalize("NFKD", s.lower().replace("’", chr(39)))
        if not unicodedata.combining(c)
    )
    pattern = r"[a-z0-9]+(?:'[a-z0-9]+)*"
    matches = list(re.finditer(pattern, norm(text)))
    words = [m.group() for m in matches]
    wt = [times[m.start()] for m in matches]
    ref = re.findall(pattern, norm(reference))
    n, m = len(words), len(ref)
    dp = np.zeros((n + 1, m + 1))
    dp[:, 0] = np.arange(n + 1)
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costs = [
                dp[i - 1, j - 1] + (words[i - 1] != ref[j - 1]),
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
            ]
            k = int(np.argmin(costs))
            dp[i, j] = costs[k]
            back[i, j] = k
    i = n
    j = int(np.argmin(dp[n]))
    mapping = {}
    while i > 0 and j > 0:
        k = back[i, j]
        if k == 0:
            if words[i - 1] == ref[j - 1]:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return words, wt, ref, mapping


def select(reference, tokens, start):
    words, wt, ref, mapping = align_words(reference, tokens)
    for offset in range(2, 18):
        crop = start + offset
        parts = []
        details = []
        for a, b in [(crop, crop + 4), (crop + 8, crop + 12)]:
            indices = [i for i, t in enumerate(wt) if a <= t < b]
            if not 2 <= len(indices) <= 14 or any(i not in mapping for i in indices):
                break
            ri = [mapping[i] for i in indices]
            if any(b - a != 1 for a, b in zip(ri, ri[1:])):
                break
            parts.append(" ".join(ref[i] for i in ri))
            details.append([{"word": words[i], "time": wt[i]} for i in indices])
        if len(parts) == 2:
            return {
                "song_crop_start": crop,
                "parts": parts,
                "matching_words": details,
                "duration": 12,
                "preserve_seconds": [4, 8],
                "source_asr_agreement": 1.0,
            }
    return None


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p = ROOT / "data/models/whisper-base.en"
    proc = WhisperProcessor.from_pretrained(p, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        p, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    rows = json.loads((ROOT / "data/candidates.json").read_text())
    refs = json.loads((ROOT / "data/reference_lyrics.json").read_text())
    previous = {
        r["id"]: r for r in json.loads((ROOT / "data/asr_context.json").read_text())
    }
    out = []
    cache = ROOT / "data/asr_windows"
    cache.mkdir(exist_ok=True)
    for row in rows:
        if row["group"] != "D1_train":
            continue
        key = next(k for k in refs if k.lower().startswith(row["title"].lower()))
        ref = refs[key]
        chosen = None
        for start in [30, 60, 90, 120, 150, 0]:
            if start + 30 > duration(ROOT / row["local_path"]):
                continue
            cp = cache / f"{row['id']}_{start}.json"
            if cp.exists():
                tokens = json.loads(cp.read_text())
            elif start == 30 and row["id"] in previous:
                tokens = previous[row["id"]]["tokens"]
                cp.write_text(json.dumps(tokens))
            else:
                x = (
                    audio(ROOT / row["local_path"], start, 30, 16000)
                    .mean(1)
                    .astype("float32")
                )
                inputs = proc(
                    x,
                    sampling_rate=16000,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                with torch.inference_mode():
                    res = model.generate(
                        **inputs,
                        max_new_tokens=220,
                        return_timestamps=True,
                        return_token_timestamps=True,
                        return_dict_in_generate=True,
                    )
                tokens = [
                    {
                        "text": proc.tokenizer.decode([int(i)]),
                        "time": float(t) + start,
                        "id": int(i),
                    }
                    for i, t in zip(res["sequences"][0], res["token_timestamps"][0])
                    if int(i) < proc.tokenizer.eos_token_id
                ]
                cp.write_text(json.dumps(tokens))
            chosen = select(ref["lyrics"], tokens, start)
            if chosen:
                break
        if chosen:
            chosen.update(
                id=row["id"],
                source_page=ref["source"],
                lyrics="[Verse]\n"
                + chosen["parts"][0]
                + "\n[Outro]\n"
                + chosen["parts"][1],
                lyrics_validation="exact word agreement between independent ASR and artist lyrics within generated intervals; automatic timestamps, not manual annotation",
                alignment_audited=False,
                sections_beats_verified=False,
                purpose="10-song repaint implementation precheck, not formal benchmark corpus",
            )
            print(
                "selected",
                row["id"],
                chosen["song_crop_start"],
                chosen["parts"],
                flush=True,
            )
            out.append(chosen)
        else:
            print("REJECTED", row["id"], "no exact-agreement crop", flush=True)
        (ROOT / "data/selected_clips.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False)
        )
    print("selected_count", len(out), flush=True)


if __name__ == "__main__":
    main()
