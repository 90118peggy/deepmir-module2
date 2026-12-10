"""Offline repository integrity and local prerequisite checks. No model execution."""

import ast
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

from project_paths import BASE, FMA_METADATA, GUIDE, ORIGINAL, ROOT, SILENCE, UPSTREAM

MODEL_MODULES = (
    "torch",
    "transformers",
    "diffusers",
    "peft",
    "numpy",
    "scipy",
    "pyloudnorm",
)
CHECK_MODULES = ("numpy", "scipy")


def archive_check(root=ROOT):
    root = Path(root)
    archive = root / "reports/pilot"
    errors = []
    try:
        recorded = json.loads((archive / "checksums.json").read_text())
        for name, expected in recorded["files"].items():
            path = archive / name
            if not path.is_file():
                errors.append(f"Missing archived report: {name}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                errors.append(f"Changed archived report: {name}")
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"Cannot read archive checksums: {exc}")
    for path in [root / "run_module2.py", *sorted((root / "scripts").glob("*.py"))]:
        try:
            ast.parse(path.read_text(), filename=str(path))
        except (OSError, SyntaxError) as exc:
            errors.append(f"Invalid source: {exc}")
    return {
        "check": "archived report hashes and Python syntax only",
        "passed": not errors,
        "model_or_audio_rerun": False,
        "errors": errors,
    }


def local_assets():
    return {
        "ACE source": UPSTREAM / "acestep",
        "ACE checkpoint": BASE / "checkpoints/acestep-v15-base",
        "VAE checkpoint": BASE / "checkpoints/vae",
        "text checkpoint": BASE / "checkpoints/Qwen3-Embedding-0.6B",
        "silence latent": SILENCE,
        "baseline WAV": ORIGINAL,
        "melody guide WAV": GUIDE,
        "FMA metadata": FMA_METADATA,
    }


def doctor():
    assets = {
        name: {"path": str(path), "present": path.exists()}
        for name, path in local_assets().items()
    }
    packages = {
        name: importlib.util.find_spec(name) is not None for name in MODEL_MODULES
    }
    programs = {name: shutil.which(name) is not None for name in ("ffmpeg", "ffprobe")}
    ready = (
        all(x["present"] for x in assets.values())
        and all(packages.values())
        and all(programs.values())
    )
    return {
        "paths_and_import_discovery_only": True,
        "ready_for_full_preparation": ready,
        "runtime_compatibility_verified": False,
        "packages": packages,
        "programs": programs,
        "assets": assets,
    }


def prerequisites(stage, arm=None, official_text=False, adapter_official=False):
    """Fail before loading large models when required inputs are unavailable."""
    paths = []
    modules = CHECK_MODULES if stage.startswith("verify") else MODEL_MODULES
    if stage in (
        "prepare",
        "train",
        "render",
        "repair-training-text",
        "prepare-official-text",
    ):
        paths += [UPSTREAM / "acestep", BASE / "checkpoints/acestep-v15-base"]
    if stage in ("prepare", "render"):
        paths += [BASE / "checkpoints/vae", SILENCE, ORIGINAL]
    if stage in ("prepare", "repair-training-text", "prepare-official-text"):
        paths += [BASE / "checkpoints/Qwen3-Embedding-0.6B"]
    if stage == "prepare":
        paths += [
            GUIDE,
            ROOT / "data/candidates.json",
            ROOT / "data/selected_clips.json",
            ROOT / "data/production_features.json",
        ]
    if stage in ("train", "repair-training-text", "verify", "verify-prep"):
        paths += [ROOT / "data/precheck_ten.json"]
    if stage in ("train", "repair-training-text"):
        cache = ROOT / (
            "data/train_cache_official"
            if official_text and stage == "train"
            else "data/train_cache"
        )
        paths += [cache]
        manifest = ROOT / "data/precheck_ten.json"
        if manifest.is_file():
            try:
                for row in json.loads(manifest.read_text()):
                    for selected_arm in (
                        [arm] if stage == "train" else ["clean", "aged"]
                    ):
                        paths.append(cache / f"{row['id']}_{selected_arm}_batch.pt")
            except (ValueError, KeyError, TypeError):
                return ["Invalid data/precheck_ten.json"]
    if stage == "render":
        inputs = ROOT / "data/demo"
        adapter = (
            ROOT
            / "outputs"
            / (f"lora_{arm}_60steps" + ("_official" if adapter_official else ""))
        )
        paths += [
            inputs / "B_source_latents.pt",
            inputs / "melody_guide_latents.pt",
            inputs / ("official_text.pt" if official_text else "text.pt"),
            adapter / "adapter_model.safetensors",
        ]
    if stage == "prepare-official-text":
        paths += [ROOT / "data/demo"]
    if stage.startswith("verify"):
        paths += [ROOT / "data/manifest.json", ORIGINAL]
    missing = [
        f"Missing input: {path}" for path in dict.fromkeys(paths) if not path.exists()
    ]
    missing += [
        f"Missing Python package: {name}"
        for name in modules
        if importlib.util.find_spec(name) is None
    ]
    if stage in ("prepare", "verify", "verify-prep"):
        missing += [
            f"Missing program: {name}"
            for name in ("ffmpeg", "ffprobe")
            if shutil.which(name) is None
        ]
    return missing
