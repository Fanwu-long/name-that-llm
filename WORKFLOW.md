# Spec-Driven Research & Engineering Workflow

This library follows a **6-step Spec-Driven Development (SDD) workflow** designed to eliminate data leakage, post-processing overfitting (e.g., our Act I `OOF 0.7365 vs. LB 0.508` failure), and silent regressions:

1. **Pre-Registered Proposal (`experiments/E*.json`)**: Declare a falsifiable hypothesis, a **single isolated variable**, explicit structural invariants, grouped split strategy, and quantitative acceptance gates (`min_delta`, `noise_floor_sigma`, `max_oof_lb_gap`) before training or submitting.
2. **Automated Spec Gate (`llm-forensics check-specs`)**: Validate every machine-readable spec against `llm_forensics.governance.spec_gate`—verifying schema completeness, arithmetic integrity (`oof_lb_gap == oof_ba - public_lb`), leakage audit flags, and negative-result documentation.
3. **Contract Tests First (`tests/`)**: Write deterministic unit and negative tests proving invalid inputs fail closed, probability conservation holds, and algorithms match exact mathematical invariants on CPU without GPU dependencies.
4. **Single Bounded Run**: Execute one controlled run per experiment ID with pinned seeds, hardware budget, and artifact digests.
5. **Grouped Evaluation & Negative-Result Preservation**: Evaluate strictly with `GroupKFold(prompt_id)` (or external blind panels); **never delete failed experiments**—mark `"decision": "rejected"` with explicit `root_cause` and `lessons_learned` so failure modes become permanent engineering guardrails.
6. **Separated Release Gate**: Confirm `python -m unittest discover -s tests -v` and `llm-forensics check-specs` pass cleanly before packaging, pushing to GitHub, or submitting to Kaggle.
