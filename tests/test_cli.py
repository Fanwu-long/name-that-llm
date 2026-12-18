"""End-to-end CLI tests for `llm_forensics.cli`."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from llm_forensics.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def test_check_specs_passes_on_repo_experiments(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["check-specs", "--experiments-dir", str(REPO_ROOT / "experiments")])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("4/4 specs passed", out)
        self.assertIn("E04_gemini4_classlm_qlora", out)

    def test_check_specs_fails_on_invalid_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "E99_broken.json"
            bad_path.write_text('{"id": "E99_broken"}', encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["check-specs", "--experiments-dir", tmp])
            self.assertEqual(rc, 1)
            self.assertIn("[FAIL]", buf.getvalue())

    def test_demo_calibrate_outputs_valid_json_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["demo-calibrate", "--samples", "54", "--seed", "7"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["n_classes"], 18)
        self.assertEqual(payload["injective_panel_unique_classes"], 18)
        self.assertEqual(payload["tag_diff_feature_dim"], 54)
        self.assertLess(
            payload["sinkhorn_l1_to_uniform_after"],
            payload["sinkhorn_l1_to_uniform_before"],
        )

    def test_train_gemini4_dry_run_requires_no_gpu(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["train-gemini4", "--dry-run", "--epochs", "3", "--lora-r", "8"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["config"]["epochs"], 3)
        self.assertEqual(payload["config"]["lora_r"], 8)


if __name__ == "__main__":
    unittest.main()
