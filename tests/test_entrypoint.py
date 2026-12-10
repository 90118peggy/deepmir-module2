"""Exercise the public CLI without models, audio, credentials or network access."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EntryPointTests(unittest.TestCase):
    def cli(self, *args, cwd=None, env=None):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "run_module2.py"), *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_archive_check_runs_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.cli("check", cwd=tmp)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertFalse(report["model_or_audio_rerun"])

    def test_invalid_adapter_pair_is_rejected_before_model_import(self):
        result = self.cli("render", "--arm", "clean", "--adapter-official")
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires render and --official-text", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_official_render_dry_run_covers_inference_and_decode(self):
        result = self.cli("render", "--arm", "aged", "--official-text", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("infer_demo.py", lines[0])
        self.assertIn("decode_demo.py", lines[1])
        self.assertTrue(all("--official-text" in line for line in lines))
        self.assertTrue(all("--adapter-official" not in line for line in lines))

    def test_missing_inputs_fail_with_actionable_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            for name in (
                "DEEPMIR_ACE_REPO",
                "DEEPMIR_MODEL_ROOT",
                "DEEPMIR_SILENCE",
                "DEEPMIR_BASELINE_WAV",
            ):
                env[name] = str(Path(tmp) / "missing")
            result = self.cli("render", "--arm", "clean", "--official-text", env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Stage not run", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_relative_asset_override_is_independent_of_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["DEEPMIR_BASELINE_WAV"] = "data/custom-baseline.wav"
            result = self.cli("doctor", cwd=tmp, env=env)
        report = json.loads(result.stdout)
        self.assertEqual(
            report["assets"]["baseline WAV"]["path"],
            str(ROOT / "data/custom-baseline.wav"),
        )

    def test_archived_evidence_tampering_is_detected(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from project_checks import archive_check

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "reports/pilot", root / "reports/pilot")
            shutil.copytree(
                ROOT / "scripts",
                root / "scripts",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            shutil.copy(ROOT / "run_module2.py", root / "run_module2.py")
            path = root / "reports/pilot/era_probe.json"
            path.write_text("{}")
            report = archive_check(root)
        self.assertFalse(report["passed"])
        self.assertIn("Changed archived report: era_probe.json", report["errors"])


if __name__ == "__main__":
    unittest.main()
