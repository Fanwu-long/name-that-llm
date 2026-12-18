"""Forensic authorship readers: Class-Tagged Discriminative LMs and Stylometry."""
from __future__ import annotations

from llm_forensics.readers.class_tagged_lm import (
    GEMINI4_AUTHORS,
    TrainConfig,
    deduplicate_external_panels,
    extract_tag_diff_features,
    head_predict_proba,
    merge_lora_weights,
    train_gemini4_pipeline,
)
from llm_forensics.readers.stylometry import (
    TYPOGRAPHIC_FEATURES,
    StyleGrams,
    detect_typographic_invariants,
    extract_typographic_matrix,
)

__all__ = [
    "GEMINI4_AUTHORS",
    "TrainConfig",
    "deduplicate_external_panels",
    "extract_tag_diff_features",
    "head_predict_proba",
    "merge_lora_weights",
    "train_gemini4_pipeline",
    "TYPOGRAPHIC_FEATURES",
    "StyleGrams",
    "detect_typographic_invariants",
    "extract_typographic_matrix",
]
