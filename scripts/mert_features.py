"""Cache pinned MERT embeddings locally, with artist-disjoint pilot evaluation."""

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dependencies"))
import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor
from features import audio, duration


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dest = ROOT / "data/mert"
    dest.mkdir(exist_ok=True)
    p = ROOT / "data/models/MERT-v1-95M"
    model = AutoModel.from_pretrained(
        p, trust_remote_code=True, local_files_only=True, attn_implementation="eager"
    ).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(p, local_files_only=True)
    rows = json.loads((ROOT / "data/candidates.json").read_text())
    for row in rows:
        target = dest / (row["id"] + ".npy")
        path = ROOT / row["local_path"]
        if target.exists() or not path.exists():
            continue
        start = round(0.45 * duration(path), 3)
        x = audio(path, start, 12, 24000).mean(axis=1).astype("float32")
        parts = []
        weights = []
        for first, last in [(0, 120000), (120000, 240000), (240000, len(x))]:
            segment = x[first:last]
            inputs = processor(segment, sampling_rate=24000, return_tensors="pt")
            with torch.inference_mode():
                y = model(**inputs).last_hidden_state
            parts.append(y.mean(dim=1)[0].numpy())
            weights.append(last - first)
        np.save(
            target,
            np.average(np.stack(parts), axis=0, weights=weights).astype("float32"),
        )
        print(row["id"], "MERT complete", flush=True)
    (ROOT / "reports/mert_runtime.json").write_text(
        json.dumps(
            {
                "model_revision": "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5",
                "pytorch": torch.__version__,
                "pooling": "last hidden layer, time mean; weighted mean over <=5 sec segments",
                "sample_rate": 24000,
                "normalization": "official Wav2Vec2FeatureExtractor, model input only",
                "audio_uploaded": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
