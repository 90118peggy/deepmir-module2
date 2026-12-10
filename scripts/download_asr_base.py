"""Fetch a stronger public ASR model for local, context-aware lyric drafts."""

import concurrent.futures
from download_models import fetch, MODELS

if __name__ == "__main__":
    files = MODELS["whisper-tiny.en"][2]
    jobs = [
        (
            "whisper-base.en",
            "openai/whisper-base.en",
            "911407f4214e0e1d82085af863093ec0b66f9cd6",
            f,
        )
        for f in files
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, jobs))
