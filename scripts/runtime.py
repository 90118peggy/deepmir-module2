"""Isolated DeepMIR paths, deterministic CPU setup, and receipts."""

import hashlib, json, resource, sys, os
from pathlib import Path
from project_paths import ROOT, REF, BASE, UPSTREAM, SILENCE, ORIGINAL, GUIDE

sys.path[:0] = [str(ROOT / "dependencies"), str(UPSTREAM)]
import torch

DTYPE = torch.bfloat16
SEED = 3029
SR = 48000


def setup():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
