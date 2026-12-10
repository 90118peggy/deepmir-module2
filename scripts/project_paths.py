"""Repository-relative external asset paths; importing this module is read-only."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def configured_path(name, default):
    """Resolve user-supplied relative paths consistently from the repository."""
    path = Path(os.environ.get(name, str(default))).expanduser()
    return path if path.is_absolute() else ROOT / path


REF = configured_path("DEEPMIR_REFERENCE_ROOT", ROOT / "external")
legacy_reference = "DEEPMIR_REFERENCE_ROOT" in os.environ
BASE = configured_path(
    "DEEPMIR_MODEL_ROOT", REF / "inference_v1" if legacy_reference else ROOT / "models"
)
UPSTREAM = configured_path(
    "DEEPMIR_ACE_REPO",
    REF / "upstream" if legacy_reference else ROOT / "external/ACE-Step-1.5",
)
SILENCE = configured_path(
    "DEEPMIR_SILENCE",
    (
        REF / "data/model-assets/silence_latent.pt"
        if legacy_reference
        else BASE / "silence_latent.pt"
    ),
)
ORIGINAL = configured_path("DEEPMIR_BASELINE_WAV", ROOT / "data/demo/original-24s.wav")
GUIDE = configured_path("DEEPMIR_GUIDE_WAV", ROOT / "data/guide/A-melody-guide.wav")
FMA_METADATA = configured_path(
    "DEEPMIR_FMA_METADATA",
    (
        REF / "data/metadata/tracks.csv"
        if legacy_reference
        else ROOT / "data/metadata/tracks.csv"
    ),
)
