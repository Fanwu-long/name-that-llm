"""Unit and negative contract tests for the 6-step Spec-Driven Governance Gate."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from llm_forensics.governance.spec_gate import (
    SpecValidationError,
    validate_experiments_dir,
    validate_spec_dict,
    validate_spec_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"


def _valid_spec() -> dict:
    return {
        "id": "E99_synthetic_gate_test",
        "title": "Synthetic Unit Test Spec for Spec Gate",
        "status": "completed",
        "decision": "accepted",
        "hypothesis": "Adding a controlled calibration factor reduces class bias on grouped prompts.",
        "single_variable": "Enable damped Sinkhorn scaling with damping=0.15.",
        "split": {
            "strategy": "GroupKFold(prompt_id)",
            "n_folds": 5,
            "leakage_checked": True,
        },
        "acceptance_gate": {
            "metric": "balanced_accuracy",
            "min_delta": 0.01,
            "noise_floor_sigma": 0.009,
            "max_oof_lb_gap": 0.03,
        },
        "metrics": {
            "oof_ba": 0.74,
            "public_lb": 0.732,
            "oof_lb_gap": 0.008,
        },
        "invariants": ["Row-simplex probabilities preserved"],
        "artifacts": ["llm_forensics/calibration/sinkhorn.py"],
    }


class TestSpecGate(unittest.TestCase):
    def test_all_four_milestone_specs_pass_gate(self) -> None:
        reports = validate_experiments_dir(EXPERIMENTS_DIR)
        self.assertGreaterEqual(len(reports), 5)
        ids = [r.spec_id for r in reports]
        self.assertEqual(
            ids,
            [
                "E01_overfit_trap_oof_vs_lb",
                "E02_multi_reader_0730",
                "E03_multi_backbone_0752_anchor",
                "E04_gemini4_classlm_qlora",
                "E05_orthogonal_stylometry_27k",
                "E06_tri27b_ortho_timeout_proof",
            ],
        )
        for rep in reports:
            self.assertTrue(rep.ok, f"Spec {rep.spec_id} failed: {rep.errors}")

    def test_rejects_overfitting_accepted_spec(self) -> None:
        bad = _valid_spec()
        bad["metrics"] = {"oof_ba": 0.7365, "public_lb": 0.508, "oof_lb_gap": 0.2285}
        errs = validate_spec_dict(bad, expected_id=bad["id"])
        self.assertTrue(any("max_oof_lb_gap" in e for e in errs))

    def test_rejects_inconsistent_oof_lb_gap_math(self) -> None:
        bad = _valid_spec()
        bad["metrics"]["oof_lb_gap"] = 0.05
        errs = validate_spec_dict(bad)
        self.assertTrue(any("does not match oof_ba - public_lb" in e for e in errs))

    def test_rejected_spec_requires_root_cause_and_lessons(self) -> None:
        bad = _valid_spec()
        bad["decision"] = "rejected"
        errs = validate_spec_dict(bad)
        self.assertTrue(any("root_cause" in e for e in errs))
        self.assertTrue(any("lessons_learned" in e for e in errs))

    def test_rejects_path_traversal_and_completed_pending(self) -> None:
        bad = _valid_spec()
        bad["decision"] = "pending"
        bad["artifacts"] = ["../secret.json"]
        errs = validate_spec_dict(bad)
        self.assertTrue(any("Completed experiments cannot have decision='pending'" in e for e in errs))
        self.assertTrue(any("safe relative POSIX paths" in e for e in errs))

    def test_validate_spec_file_catches_duplicate_json_keys_and_id_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "E99_wrong_name.json"
            p.write_text(json.dumps(_valid_spec()), encoding="utf-8")
            rep = validate_spec_file(p)
            self.assertFalse(rep.ok)
            self.assertTrue(any("filename stem" in e for e in rep.errors))

            dup = Path(tmp) / "E98_dup.json"
            dup.write_text('{"id": "E98_dup", "id": "E98_dup"}', encoding="utf-8")
            rep_dup = validate_spec_file(dup)
            self.assertFalse(rep_dup.ok)
            self.assertTrue(any("Duplicate JSON key" in e for e in rep_dup.errors))

    def test_missing_dir_raises(self) -> None:
        with self.assertRaises(SpecValidationError):
            validate_experiments_dir(EXPERIMENTS_DIR / "does_not_exist")


if __name__ == "__main__":
    unittest.main()
