"""User entry point: inspect the saved pilot or execute one local experiment stage."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def commands_for(args):
    official = ["--official-text"] if args.official_text else []
    adapter = ["--adapter-official"] if args.adapter_official else []
    if args.stage == "prepare":
        return [
            ("prepare_selected.py", stage)
            for stage in ("wave", "vae", "text", "condition")
        ] + [("prepare_demo.py",)]
    if args.stage == "repair-training-text":
        return [("repair_training_conditions.py",)]
    if args.stage == "prepare-official-text":
        return [("prepare_official_text.py",)]
    if args.stage == "train":
        return [("train_lora.py", "--arm", args.arm, "--steps", "60", *official)]
    if args.stage == "render":
        return [
            ("infer_demo.py", "--arm", args.arm, "--steps", "50", *official, *adapter),
            ("decode_demo.py", "--arm", args.arm, *official, *adapter),
        ]
    if args.stage in ("verify", "verify-prep"):
        return [
            (
                "validate.py",
                "--stage",
                "complete" if args.stage == "verify" else "prep",
                *official,
            )
        ]
    return []


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="DeepMIR Module 2 pilot: archived evidence and local stage runner."
    )
    parser.add_argument(
        "stage",
        choices=[
            "status",
            "check",
            "doctor",
            "verify-prep",
            "prepare",
            "prepare-official-text",
            "repair-training-text",
            "train",
            "render",
            "verify",
        ],
    )
    parser.add_argument("--arm", choices=["clean", "aged"])
    parser.add_argument("--official-text", action="store_true")
    parser.add_argument("--adapter-official", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stage commands without imports, downloads or model execution.",
    )
    args = parser.parse_args(argv)
    if args.stage in ("train", "render") and not args.arm:
        parser.error("--arm is required for train/render")
    if args.arm and args.stage not in ("train", "render"):
        parser.error("--arm is supported only for train/render")
    if args.adapter_official and (args.stage != "render" or not args.official_text):
        parser.error("--adapter-official requires render and --official-text")
    if args.official_text and args.stage not in ("train", "render", "verify"):
        parser.error("--official-text is supported only for train/render/verify")
    if args.dry_run and args.stage in ("status", "check", "doctor"):
        parser.error("--dry-run applies to executable stages only")

    from project_checks import archive_check, doctor, prerequisites

    if args.stage == "check":
        report = archive_check()
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if args.stage == "doctor":
        report = doctor()
        print(json.dumps(report, indent=2))
        return 0 if report["ready_for_full_preparation"] else 2
    if args.stage == "status":
        print(
            "ARCHIVED PILOT: reports/pilot/ (historical evidence; not a fresh model run)"
        )
        print("FORMAL RESEARCH GOAL: not validated")
        for rel in [
            "data/precheck_ten.json",
            "outputs/lora_clean_60steps/training.json",
            "outputs/lora_aged_60steps/training.json",
            "outputs/demo_clean_official/pcm_validation.json",
            "outputs/demo_aged_official/pcm_validation.json",
            "reports/validation_complete_official.json",
        ]:
            print(
                ("LOCAL PRESENT " if (ROOT / rel).exists() else "LOCAL MISSING ") + rel
            )
        return 0

    commands = [
        [sys.executable, str(ROOT / "scripts" / name), *flags]
        for name, *flags in commands_for(args)
    ]
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return 0
    missing = prerequisites(
        args.stage, args.arm, args.official_text, args.adapter_official
    )
    if missing:
        print(
            "Stage not run. Restore the required inputs (see docs/REPRODUCE.md):",
            file=sys.stderr,
        )
        print("\n".join(missing), file=sys.stderr)
        return 2
    if args.stage == "train" and not args.official_text:
        print(
            "Historical training mode: uses the earlier lyric format. See docs/REPRODUCE.md.",
            file=sys.stderr,
        )
    for folder in ("data", "outputs", "reports"):
        (ROOT / folder).mkdir(exist_ok=True)
    for command in commands:
        print("RUN " + shlex.join(command), flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
        except subprocess.CalledProcessError as exc:
            return exc.returncode or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
