"""Download only public inference assets, pinned by repository revision."""

import concurrent.futures, hashlib, json, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "whisper-tiny.en": (
        "openai/whisper-tiny.en",
        "87c7102498dcde7456f24cfd30239ca606ed9063",
        [
            "README.md",
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "normalizer.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ],
    ),
    "MERT-v1-95M": (
        "m-a-p/MERT-v1-95M",
        "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5",
        [
            "README.md",
            "config.json",
            "configuration_MERT.py",
            "modeling_MERT.py",
            "preprocessor_config.json",
            "pytorch_model.bin",
        ],
    ),
}


def fetch(job):
    name, repo, rev, file = job
    dest = ROOT / "data/models" / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / file
    if path.exists() and path.with_suffix(path.suffix + ".receipt.json").exists():
        return
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{file}"
    with (
        urllib.request.urlopen(url, timeout=90) as r,
        path.with_suffix(path.suffix + ".partial").open("wb") as w,
    ):
        size = 0
        sha = hashlib.sha256()
        while chunk := r.read(1024 * 1024):
            size += len(chunk)
            if size > 450_000_000:
                raise ValueError("asset exceeds budget")
            sha.update(chunk)
            w.write(chunk)
    path.with_suffix(path.suffix + ".partial").replace(path)
    path.with_suffix(path.suffix + ".receipt.json").write_text(
        json.dumps({"url": url, "sha256": sha.hexdigest(), "bytes": size}, indent=2)
    )
    print(name, file, size, flush=True)


if __name__ == "__main__":
    jobs = [
        (name, repo, rev, f)
        for name, (repo, rev, files) in MODELS.items()
        for f in files
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, jobs))
