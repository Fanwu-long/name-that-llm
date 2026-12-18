"""Typographic invariant detectors and within-family TF-IDF residual stylometry.

Provides:
- `detect_typographic_invariants(text)`: quantifies three high-precision forensic
  typographic invariants (`spaced_punct`, `curly_quotes`, `em_dash`).
- `StyleGrams`: conservative within-family TF-IDF + typographic sibling disambiguator
  that re-ranks disputed intra-family siblings while strictly conserving cross-family
  probability mass (`logsumexp` invariant).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

TYPOGRAPHIC_FEATURES: tuple[str, ...] = ("spaced_punct", "curly_quotes", "em_dash")

_SPACED_PUNCT_RE = re.compile(r"[ \t\u00a0\u202f]+[:;!?]")
_CURLY_QUOTES_RE = re.compile(r"[\u2018\u2019\u201c\u201d]")
_EM_DASH_RE = re.compile(r"\u2014")


def detect_typographic_invariants(text: str) -> dict[str, float]:
    """Measure normalized typographic forensic invariant rates per 100 characters.

    Features:
    - `spaced_punct`: whitespace immediately preceding `:` `;` `!` `?`
    - `curly_quotes`: Unicode smart/curly quotation marks (`‘` `’` `“` `”`)
    - `em_dash`: Unicode em-dash (`—`)
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str text, got {type(text).__name__}")
    denom = max(len(text), 1) / 100.0
    return {
        "spaced_punct": float(len(_SPACED_PUNCT_RE.findall(text)) / denom),
        "curly_quotes": float(len(_CURLY_QUOTES_RE.findall(text)) / denom),
        "em_dash": float(len(_EM_DASH_RE.findall(text)) / denom),
    }


def extract_typographic_matrix(texts: Sequence[str]) -> np.ndarray:
    """Extract an `(N, 3)` float64 matrix of typographic invariant features."""
    rows = [detect_typographic_invariants(t) for t in texts]
    if not rows:
        return np.zeros((0, len(TYPOGRAPHIC_FEATURES)), dtype=np.float64)
    return np.asarray(
        [[r[k] for k in TYPOGRAPHIC_FEATURES] for r in rows],
        dtype=np.float64,
    )


def infer_family_name(label: str) -> str:
    """Map a model label (e.g. `gemini-3.7-flash`) to its model family prefix (`gemini`)."""
    head = str(label).strip().lower().split("-", 1)[0]
    if head.startswith("qwen"):
        return "qwen"
    return head


@dataclass
class _FamilyModel:
    family: str
    class_indices: np.ndarray
    class_names: tuple[str, ...]
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    reliability: float
    oof_balanced_accuracy: float | None


class StyleGrams:
    """Within-family TF-IDF + typographic residual sibling disambiguator.

    Trains independent lightweight character/word n-gram linear classifiers inside each
    multi-member model family (e.g. `gemini`, `gpt`, `claude`, `glm`). At inference time,
    `apply_residual` softly blends the sibling posterior on disputed rows (small top-2
    margin) while keeping total family log-probability mass strictly unchanged.
    """

    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = (2, 4),
        analyzer: str = "char_wb",
        max_features: int = 8000,
        C: float = 0.5,
        max_alpha: float = 0.12,
        margin_threshold: float = 0.65,
        use_typographic: bool = True,
        min_df: int = 1,
    ) -> None:
        if not (0.0 <= max_alpha <= 1.0):
            raise ValueError(f"max_alpha must be in [0, 1], got {max_alpha}")
        if margin_threshold <= 0.0:
            raise ValueError(f"margin_threshold must be > 0, got {margin_threshold}")
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.max_features = max_features
        self.C = C
        self.max_alpha = max_alpha
        self.margin_threshold = margin_threshold
        self.use_typographic = use_typographic
        self.min_df = min_df
        self._families: dict[str, _FamilyModel] = {}
        self._labels: tuple[str, ...] = ()

    @property
    def fitted_families(self) -> tuple[str, ...]:
        return tuple(sorted(self._families.keys()))

    def _featurize(self, vec: TfidfVectorizer, texts: Sequence[str], fit: bool) -> csr_matrix:
        x_tfidf = vec.fit_transform(texts) if fit else vec.transform(texts)
        if not self.use_typographic:
            return x_tfidf
        typo = csr_matrix(extract_typographic_matrix(texts))
        return hstack([x_tfidf, typo], format="csr")

    def fit(
        self,
        texts: Sequence[str],
        y: Sequence[int],
        labels: Sequence[str],
        *,
        groups: Sequence[Any] | None = None,
        families: Mapping[str, Sequence[str]] | None = None,
        n_splits: int = 5,
    ) -> "StyleGrams":
        """Fit per-family TF-IDF + typographic classifiers with optional GroupKFold gating."""
        texts_list = [str(t) for t in texts]
        y_arr = np.asarray(y, dtype=np.int64)
        labels_tuple = tuple(str(lbl) for lbl in labels)
        if len(texts_list) != len(y_arr):
            raise ValueError("texts and y must have identical length")
        if groups is not None and len(groups) != len(y_arr):
            raise ValueError("groups and y must have identical length")

        self._labels = labels_tuple
        self._families = {}

        if families is None:
            fam_map: dict[str, list[int]] = {}
            for idx, lbl in enumerate(labels_tuple):
                fam_map.setdefault(infer_family_name(lbl), []).append(idx)
        else:
            label_to_idx = {lbl: idx for idx, lbl in enumerate(labels_tuple)}
            fam_map = {
                fam: [label_to_idx[name] for name in members if name in label_to_idx]
                for fam, members in families.items()
            }

        grp_arr = np.asarray(groups) if groups is not None else None

        for fam, cols_list in sorted(fam_map.items()):
            cols = np.asarray(sorted(cols_list), dtype=np.int64)
            if len(cols) < 2:
                continue
            inds = np.flatnonzero(np.isin(y_arr, cols))
            if len(inds) < len(cols) * 2:
                continue
            fam_texts = [texts_list[i] for i in inds]
            target = np.searchsorted(cols, y_arr[inds])
            if len(np.unique(target)) < len(cols):
                continue

            oof_ba: float | None = None
            reliability = 1.0
            if grp_arr is not None:
                fam_grp = grp_arr[inds]
                unique_g = len(np.unique(fam_grp))
                splits = min(n_splits, unique_g)
                if splits >= 2:
                    oof_pred = np.empty(len(target), dtype=np.int64)
                    gkf = GroupKFold(n_splits=splits)
                    valid_cv = True
                    for tr_i, va_i in gkf.split(fam_texts, target, groups=fam_grp):
                        if len(np.unique(target[tr_i])) < len(cols):
                            valid_cv = False
                            break
                        cv_vec = TfidfVectorizer(
                            analyzer=self.analyzer,
                            ngram_range=self.ngram_range,
                            max_features=self.max_features,
                            min_df=self.min_df,
                            sublinear_tf=True,
                        )
                        x_tr = self._featurize(cv_vec, [fam_texts[i] for i in tr_i], fit=True)
                        x_va = self._featurize(cv_vec, [fam_texts[i] for i in va_i], fit=False)
                        clf_cv = LogisticRegression(
                            C=self.C, max_iter=500, class_weight="balanced"
                        )
                        clf_cv.fit(x_tr, target[tr_i])
                        oof_pred[va_i] = clf_cv.predict(x_va)
                    if valid_cv:
                        oof_ba = float(balanced_accuracy_score(target, oof_pred))
                        chance = 1.0 / len(cols)
                        reliability = float(np.clip((oof_ba - chance) / 0.15, 0.0, 1.0))

            vec = TfidfVectorizer(
                analyzer=self.analyzer,
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                min_df=self.min_df,
                sublinear_tf=True,
            )
            x_full = self._featurize(vec, fam_texts, fit=True)
            clf = LogisticRegression(C=self.C, max_iter=500, class_weight="balanced")
            clf.fit(x_full, target)

            self._families[fam] = _FamilyModel(
                family=fam,
                class_indices=cols,
                class_names=tuple(labels_tuple[c] for c in cols),
                vectorizer=vec,
                classifier=clf,
                reliability=reliability,
                oof_balanced_accuracy=oof_ba,
            )

        return self

    def predict_family_proba(self, family: str, texts: Sequence[str]) -> np.ndarray:
        """Predict intra-family sibling probabilities for a fitted model family."""
        if family not in self._families:
            raise KeyError(f"Family '{family}' is not fitted (available: {self.fitted_families})")
        fm = self._families[family]
        x_q = self._featurize(fm.vectorizer, [str(t) for t in texts], fit=False)
        return np.asarray(fm.classifier.predict_proba(x_q), dtype=np.float64)

    def apply_residual(
        self,
        logits: np.ndarray,
        texts: Sequence[str],
    ) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
        """Conservatively re-rank disputed siblings while conserving family log-mass.

        For every fitted family `F`:
        `logsumexp(out[:, cols_F], axis=1) == logsumexp(logits[:, cols_F], axis=1)`
        holds to machine precision (`atol=1e-8`), guaranteeing zero cross-family drift.
        """
        out = np.asarray(logits, dtype=np.float64).copy()
        if out.ndim != 2 or out.shape[0] != len(texts):
            raise ValueError(f"logits shape {out.shape} does not match len(texts)={len(texts)}")
        if not np.isfinite(out).all():
            raise ValueError("logits must be finite")

        diagnostics: dict[str, dict[str, Any]] = {}
        for fam, fm in self._families.items():
            cols = fm.class_indices
            if fm.reliability <= 0.0:
                diagnostics[fam] = {
                    "reliability": 0.0,
                    "oof_balanced_accuracy": fm.oof_balanced_accuracy,
                    "alpha_mean": 0.0,
                    "changed_within_family": 0,
                }
                continue

            style_p = np.maximum(self.predict_family_proba(fam, texts), 1e-8)
            old_logits = out[:, cols].copy()
            old_p = softmax(old_logits, axis=1)
            part = np.partition(old_p, -2, axis=1)
            margin = part[:, -1] - part[:, -2]
            gate = np.clip((self.margin_threshold - margin) / self.margin_threshold, 0.0, 1.0)
            strength = (self.max_alpha * fm.reliability) * gate

            mixed = (1.0 - strength[:, None]) * old_p + strength[:, None] * style_p
            mixed = np.maximum(mixed, 1e-12)
            mixed /= mixed.sum(axis=1, keepdims=True)
            out[:, cols] = logsumexp(old_logits, axis=1, keepdims=True) + np.log(mixed)

            diagnostics[fam] = {
                "reliability": fm.reliability,
                "oof_balanced_accuracy": fm.oof_balanced_accuracy,
                "alpha_mean": float(strength.mean()),
                "alpha_max": float(strength.max()),
                "changed_within_family": int(np.sum(old_p.argmax(axis=1) != mixed.argmax(axis=1))),
            }

        return out, diagnostics
