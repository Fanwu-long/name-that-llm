"""Posterior calibration: Entropic Optimal Transport (Sinkhorn) & prompt-group DP / paired LDA."""
from __future__ import annotations

from llm_forensics.calibration.prompt_grouping import (
    PairedContrastModel,
    fit_paired_contrast,
    recover_prompt_groups,
    solve_injective_group,
)
from llm_forensics.calibration.sinkhorn import sinkhorn_balance, sinkhorn_log_blend

__all__ = [
    "sinkhorn_balance",
    "sinkhorn_log_blend",
    "PairedContrastModel",
    "fit_paired_contrast",
    "recover_prompt_groups",
    "solve_injective_group",
]
