"""Prompt-group injective assignment DP and paired-prompt Fisher LDA sibling contrast.

Exploits two structural invariants of LLM evaluation panels:
1. **Injective Prompt-Group Assignment (`solve_injective_group`)**: Within a matched
   prompt panel, each LLM writes at most one passage; maximizing total joint log-likelihood
   subject to distinct class assignments yields a provably optimal global matching.
2. **Paired-Prompt Sibling Contrast (`fit_paired_contrast`)**: Subtracting embeddings of
   two sibling models answering the *same* prompt cancels topical prompt variance, allowing
   regularized Fisher LDA to isolate pure authorial style separation (ATLAS-style).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def solve_injective_group(
    log_probs: np.ndarray,
    *,
    allow_overflow: bool = False,
) -> tuple[np.ndarray, float]:
    """Solve exact maximum-weight injective class assignment for a prompt group.

    Args:
        log_probs: Finite `(M, C)` matrix of log-probabilities (or log-potentials) for
            `M` passages sharing a prompt across `C` candidate model classes.
        allow_overflow: If `False` (default), enforces strict injectivity (`M <= C`) and
            raises `ValueError` when `M > C`. If `True`, assigns overflowing passages in
            repeated balanced injective passes.

    Returns:
        `(assigned_classes, total_score)` where `assigned_classes` has shape `(M,)`
        with distinct class IDs (when `M <= C`), maximizing `sum_i log_probs[i, a_i]`.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or lp.shape[0] < 1 or lp.shape[1] < 1:
        raise ValueError(f"Expected 2D non-empty log_probs (M, C), got shape {lp.shape}")
    if not np.isfinite(lp).all():
        raise ValueError("log_probs must contain only finite values")

    m, c = lp.shape
    if m > c and not allow_overflow:
        raise ValueError(
            f"Strict injective assignment requires M <= C, got M={m} passages and C={c} classes"
        )

    if m <= c:
        row_ind, col_ind = linear_sum_assignment(-lp)
        assigned = np.empty(m, dtype=np.int64)
        assigned[row_ind] = col_ind
        total_score = float(lp[np.arange(m), assigned].sum())
        return assigned, total_score

    # Overflow mode: iteratively assign up to C passages per injective pass.
    assigned = np.full(m, -1, dtype=np.int64)
    remaining = np.arange(m, dtype=np.int64)
    while len(remaining) > 0:
        sub = lp[remaining]
        r_idx, c_idx = linear_sum_assignment(-sub)
        chosen_rows = remaining[r_idx]
        assigned[chosen_rows] = c_idx
        mask = np.ones(len(remaining), dtype=bool)
        mask[r_idx] = False
        remaining = remaining[mask]
    total_score = float(lp[np.arange(m), assigned].sum())
    return assigned, total_score


def recover_prompt_groups(
    texts: Sequence[str],
    *,
    n_classes: int = 18,
    k_factor: float = 1.33,
    max_cluster: int | None = None,
) -> list[np.ndarray]:
    """Recover approximate same-prompt groups via average-linkage TF-IDF clustering."""
    n = len(texts)
    if n == 0:
        return []
    if n < max(4, n_classes * 2):
        return [np.arange(n, dtype=np.int64)]

    k = max(2, min(n, int(round(n / float(n_classes) * k_factor))))
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 1), min_df=1, sublinear_tf=True)
    x = normalize(vec.fit_transform([str(t) for t in texts]))
    dist = 1.0 - (x @ x.T).toarray()
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, None)
    z = linkage(squareform(dist, checks=False), method="average")
    cluster_ids = fcluster(z, t=k, criterion="maxclust")
    groups = [np.flatnonzero(cluster_ids == cid) for cid in range(1, int(cluster_ids.max()) + 1)]
    groups = [g for g in groups if len(g) > 0]

    if max_cluster is not None and max_cluster > 0:
        chunked: list[np.ndarray] = []
        for g in groups:
            for start in range(0, len(g), max_cluster):
                chunked.append(g[start : start + max_cluster])
        groups = chunked
    return groups


@dataclass(frozen=True)
class PairedContrastModel:
    """Regularized paired-prompt Fisher LDA direction separating two sibling classes."""

    class_a: int
    class_b: int
    direction: np.ndarray  # unit vector pointing from class_a toward class_b
    midpoint: float  # decision threshold on single-sample projection w^T x
    scale: float  # logistic slope calibrated from paired margins
    n_pairs: int

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        """Project `(N, D)` or `(D,)` embeddings onto the sibling contrast direction."""
        arr = np.asarray(embeddings, dtype=np.float64)
        if arr.ndim == 1:
            return np.asarray([float(arr @ self.direction)], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.direction.shape[0]:
            raise ValueError(
                f"Expected embeddings with dim {self.direction.shape[0]}, got shape {arr.shape}"
            )
        return arr @ self.direction

    def score_pair(self, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """Signed contrast `w^T (emb_b - emb_a)` (> 0 favors `(class_a, class_b)` ordering)."""
        diff = np.asarray(emb_b, dtype=np.float64) - np.asarray(emb_a, dtype=np.float64)
        if diff.shape != self.direction.shape:
            raise ValueError(
                f"Expected vectors of shape {self.direction.shape}, got {diff.shape}"
            )
        return float(diff @ self.direction)

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Return `(N, 2)` probabilities `[P(class_a), P(class_b)]` for single passages."""
        margins = self.scale * (self.project(embeddings) - self.midpoint)
        p_b = 1.0 / (1.0 + np.exp(-np.clip(margins, -40.0, 40.0)))
        return np.stack([1.0 - p_b, p_b], axis=1)


def fit_paired_contrast(
    embeddings: np.ndarray,
    y: Sequence[int],
    prompt_ids: Sequence[Any],
    class_a: int,
    class_b: int,
    *,
    reg: float = 0.1,
) -> PairedContrastModel:
    """Fit a prompt-invariant Fisher LDA direction on matched `(class_a, class_b)` pairs.

    For every prompt `p` containing both `class_a` and `class_b`, forms the within-prompt
    difference `delta_p = mean(x_{p,b}) - mean(x_{p,a})` to cancel topical prompt shifts,
    then computes the shrinkage-regularized Fisher LDA direction `w = Sigma_reg^{-1} mu`.
    """
    if class_a == class_b:
        raise ValueError("class_a and class_b must be distinct")
    if not (0.0 < reg <= 1.0):
        raise ValueError(f"reg must lie in (0, 1], got {reg}")

    x = np.asarray(embeddings, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if x.ndim != 2 or len(x) != len(y_arr) or len(prompt_ids) != len(y_arr):
        raise ValueError("embeddings, y, and prompt_ids must have aligned first dimension")
    if not np.isfinite(x).all():
        raise ValueError("embeddings must contain only finite values")

    by_prompt: dict[Any, dict[int, list[np.ndarray]]] = {}
    for row, lbl, pid in zip(x, y_arr, prompt_ids):
        if lbl in (class_a, class_b):
            by_prompt.setdefault(pid, {class_a: [], class_b: []})[int(lbl)].append(row)

    deltas: list[np.ndarray] = []
    mean_a_list: list[np.ndarray] = []
    mean_b_list: list[np.ndarray] = []
    for bucket in by_prompt.values():
        if bucket[class_a] and bucket[class_b]:
            xa = np.mean(bucket[class_a], axis=0)
            xb = np.mean(bucket[class_b], axis=0)
            deltas.append(xb - xa)
            mean_a_list.append(xa)
            mean_b_list.append(xb)

    if len(deltas) < 2:
        raise ValueError(
            f"Need at least 2 matched prompts containing both {class_a} and {class_b}, found {len(deltas)}"
        )

    delta_mat = np.stack(deltas, axis=0)  # (P, D)
    mu = delta_mat.mean(axis=0)
    d = x.shape[1]

    centered = delta_mat - mu[None, :]
    cov = (centered.T @ centered) / max(len(deltas) - 1, 1)
    trace_scale = float(np.trace(cov)) / float(d)
    if trace_scale <= 1e-12:
        trace_scale = 1.0
    sigma_reg = (1.0 - reg) * cov + reg * trace_scale * np.eye(d, dtype=np.float64)

    w = np.linalg.solve(sigma_reg, mu)
    norm = float(np.linalg.norm(w))
    if norm <= 1e-12:
        raise ValueError("Paired contrast collapsed to zero direction")
    w = w / norm
    if float(w @ mu) < 0.0:
        w = -w

    proj_a = np.stack(mean_a_list, axis=0) @ w
    proj_b = np.stack(mean_b_list, axis=0) @ w
    midpoint = 0.5 * float(proj_a.mean() + proj_b.mean())
    pair_margins = delta_mat @ w
    margin_std = float(np.std(pair_margins)) + 1e-6
    scale = float(np.clip(float(pair_margins.mean()) / (margin_std ** 2), 0.1, 20.0))

    return PairedContrastModel(
        class_a=int(class_a),
        class_b=int(class_b),
        direction=w,
        midpoint=midpoint,
        scale=scale,
        n_pairs=len(deltas),
    )
