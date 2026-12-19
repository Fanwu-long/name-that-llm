"""LLM Forensics & Attribution Library (`llm-forensics`).

Modular components for 18-class LLM authorship forensics:
- `llm_forensics.readers`: Class-tagged discriminative LM features/training & typographic stylometry.
- `llm_forensics.calibration`: Entropic Optimal Transport (Sinkhorn-Knopp) & prompt-group DP / paired LDA.
- `llm_forensics.governance`: 6-step Spec-Driven Development (SDD) experiment gate validator.
"""
from __future__ import annotations

__version__ = "2.0.0"

LABELS: tuple[str, ...] = (
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
)

from llm_forensics.calibration.prompt_grouping import (
    PairedContrastModel,
    fit_paired_contrast,
    recover_prompt_groups,
    solve_injective_group,
)
from llm_forensics.calibration.sinkhorn import sinkhorn_balance, sinkhorn_log_blend
from llm_forensics.governance.spec_gate import (
    SpecReport,
    SpecValidationError,
    validate_experiments_dir,
    validate_spec_dict,
    validate_spec_file,
)
from llm_forensics.readers.class_tagged_lm import (
    GEMINI4_AUTHORS,
    TrainConfig,
    extract_tag_diff_features,
    head_predict_proba,
    merge_lora_weights,
)
from llm_forensics.readers.stylometry import (
    TYPOGRAPHIC_FEATURES,
    TYPOGRAPHY_22D_NAMES,
    OrthogonalStylometryClassifier,
    StyleGrams,
    detect_typographic_invariants,
    extract_22d_typography_dict,
    extract_22d_typography_matrix,
    extract_typographic_matrix,
    inspect_passage_forensics,
)

__all__ = [
    "__version__",
    "LABELS",
    "GEMINI4_AUTHORS",
    "TrainConfig",
    "extract_tag_diff_features",
    "head_predict_proba",
    "merge_lora_weights",
    "TYPOGRAPHIC_FEATURES",
    "TYPOGRAPHY_22D_NAMES",
    "OrthogonalStylometryClassifier",
    "StyleGrams",
    "detect_typographic_invariants",
    "extract_22d_typography_dict",
    "extract_22d_typography_matrix",
    "extract_typographic_matrix",
    "inspect_passage_forensics",
    "sinkhorn_balance",
    "sinkhorn_log_blend",
    "PairedContrastModel",
    "fit_paired_contrast",
    "recover_prompt_groups",
    "solve_injective_group",
    "SpecReport",
    "SpecValidationError",
    "validate_experiments_dir",
    "validate_spec_dict",
    "validate_spec_file",
]
