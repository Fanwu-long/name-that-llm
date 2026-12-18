"""Entropic Optimal Transport / Sinkhorn-Knopp macro-recall posterior balancer.

Grounded in Sinkhorn Distances (Cuturi, NeurIPS 2013): iteratively scales class
marginals to align predicted posterior sums with a target class prior (typically
uniform `1/C` for Macro-Averaged Recall / Balanced Accuracy) while preserving
strict row-simplex probabilities.
"""
from __future__ import annotations

import numpy as np


def _validate_probs(probs: np.ndarray, eps: float) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D probability matrix (N>=1, C>=2), got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Probability matrix contains non-finite values")
    if np.any(arr < 0.0):
        raise ValueError("Probability matrix must be non-negative")
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums <= eps):
        raise ValueError("Probability matrix contains an all-zero row")
    return arr / row_sums


def _validate_prior(target_prior: np.ndarray | None, n_classes: int, eps: float) -> np.ndarray:
    if target_prior is None:
        return np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    prior = np.asarray(target_prior, dtype=np.float64)
    if prior.ndim != 1 or prior.shape[0] != n_classes:
        raise ValueError(f"target_prior must be 1D of length {n_classes}, got shape {prior.shape}")
    if not np.isfinite(prior).all() or np.any(prior <= 0.0):
        raise ValueError("target_prior must contain strictly positive finite entries")
    total = float(prior.sum())
    if total <= eps:
        raise ValueError("target_prior must sum to a positive value")
    return prior / total


def sinkhorn_balance(
    probs: np.ndarray,
    target_prior: np.ndarray | None = None,
    iters: int = 100,
    damping: float = 0.15,
    eps: float = 1e-12,
) -> np.ndarray:
    """Balance an `(N, C)` posterior matrix to match `target_prior` via damped Sinkhorn-Knopp.

    Args:
        probs: Non-negative `(N, C)` matrix of class probabilities (row-normalized internally).
        target_prior: Desired length-`C` marginal distribution (defaults to uniform `1/C`).
        iters: Number of Sinkhorn-Knopp column/row scaling iterations (`>= 1`).
        damping: Multiplicative step damping in `[0.0, 1.0)`. `0.0` performs undamped IPF;
            higher values smoothly dampen column scaling updates (`factor ** (1 - damping)`).
        eps: Positive numerical floor preventing division by zero.

    Returns:
        Row-stochastic `(N, C)` posterior matrix aligned toward `target_prior`.
    """
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must lie in [0.0, 1.0), got {damping}")

    p = _validate_probs(probs, eps)
    n, c = p.shape
    target = _validate_prior(target_prior, c, eps)

    # Apply tiny floor before multiplicative scaling so strictly-zero entries cannot trap marginals.
    mat = np.maximum(p, eps)
    mat /= mat.sum(axis=1, keepdims=True)
    step_exp = 1.0 - float(damping)

    for _ in range(iters):
        col_sum = mat.sum(axis=0)
        factor = (n * target) / np.maximum(col_sum, eps)
        if damping > 0.0:
            factor = np.power(factor, step_exp)
        mat = mat * factor[None, :]
        mat /= np.maximum(mat.sum(axis=1, keepdims=True), eps)

    return mat


def sinkhorn_log_blend(
    probs: np.ndarray,
    target_prior: np.ndarray | None = None,
    *,
    alpha: float = 0.30,
    prior_mix: float = 0.35,
    iters: int = 100,
    damping: float = 0.15,
    eps: float = 1e-12,
) -> np.ndarray:
    """Conservative log-domain blend of raw posteriors and Sinkhorn-balanced posteriors.

    Mirrors the verified multi-reader decision layer (`(1 - alpha) * log(P) + alpha * log(A)`),
    where the Sinkhorn target interpolates between the empirical batch marginal and `target_prior`.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if not (0.0 <= prior_mix <= 1.0):
        raise ValueError(f"prior_mix must lie in [0, 1], got {prior_mix}")

    p = _validate_probs(probs, eps)
    c = p.shape[1]
    prior = _validate_prior(target_prior, c, eps)
    empirical = np.maximum(p.mean(axis=0), 1e-6)
    empirical /= empirical.sum()
    mixed_target = (1.0 - prior_mix) * empirical + prior_mix * prior
    mixed_target = np.maximum(mixed_target, 1e-6)
    mixed_target /= mixed_target.sum()

    balanced = sinkhorn_balance(p, target_prior=mixed_target, iters=iters, damping=damping, eps=eps)
    return (1.0 - alpha) * np.log(p + eps) + alpha * np.log(balanced + eps)
