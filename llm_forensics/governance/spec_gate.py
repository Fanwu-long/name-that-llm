"""6-step Spec-Driven Development (SDD) experiment gate validator.

Enforces machine-verifiable guardrails on `experiments/E*.json`:
1. Pre-registered single-variable hypothesis & explicit invariants.
2. Strict leakage-checked grouped split declaration.
3. Quantitative acceptance gate (`metric`, `min_delta`, `noise_floor_sigma`, `max_oof_lb_gap`).
4. Arithmetic consistency of reported OOF vs. Public LB gaps (`oof_ba - public_lb == oof_lb_gap`).
5. Anti-overfitting acceptance guard (`accepted` specs cannot exceed `max_oof_lb_gap`).
6. Negative-result preservation (`rejected` specs MUST record `root_cause` & `lessons_learned`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any, Mapping

SPEC_ID_RE = re.compile(r"^E\d{2}_[a-z0-9_]{3,64}$")
ALLOWED_STATUSES: frozenset[str] = frozenset({"draft", "frozen", "completed", "archived"})
ALLOWED_DECISIONS: frozenset[str] = frozenset({"accepted", "rejected", "pending"})
ALLOWED_METRICS: frozenset[str] = frozenset({"balanced_accuracy", "macro_recall"})
MAX_SPEC_BYTES = 1 << 20


class SpecValidationError(ValueError):
    """Raised when an experiment spec violates the 6-step governance contract."""


@dataclass(frozen=True)
class SpecReport:
    """Validation result for a single experiment specification file."""

    spec_id: str
    path: Path
    status: str
    decision: str
    ok: bool
    errors: tuple[str, ...] = field(default_factory=tuple)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_safe_rel_path(rel: Any) -> bool:
    if not isinstance(rel, str) or not rel.strip():
        return False
    if any(ch in rel for ch in ("\\", ":", "\0", "*", "?", "<", ">", '"', "|")):
        return False
    w = PureWindowsPath(rel)
    p = PurePosixPath(rel)
    if w.drive or w.root or p.is_absolute():
        return False
    parts = rel.split("/")
    return all(seg not in ("", ".", "..") and not seg.endswith((" ", ".")) for seg in parts)


def validate_spec_dict(spec: Mapping[str, Any], *, expected_id: str | None = None) -> list[str]:
    """Validate a parsed experiment specification dict and return a list of error strings."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return ["Top-level spec must be a JSON object"]

    spec_id = spec.get("id")
    if not isinstance(spec_id, str) or not SPEC_ID_RE.fullmatch(spec_id):
        errors.append("Field 'id' must match ^E\\d{2}_[a-z0-9_]{3,64}$")
    elif expected_id is not None and spec_id != expected_id:
        errors.append(f"Spec id '{spec_id}' does not match filename stem '{expected_id}'")

    for text_field in ("title", "hypothesis", "single_variable"):
        val = spec.get(text_field)
        if not isinstance(val, str) or len(val.strip()) < 8:
            errors.append(f"Field '{text_field}' must be a descriptive string (>= 8 chars)")

    status = spec.get("status")
    decision = spec.get("decision")
    if status not in ALLOWED_STATUSES:
        errors.append(f"Field 'status' must be one of {sorted(ALLOWED_STATUSES)}")
    if decision not in ALLOWED_DECISIONS:
        errors.append(f"Field 'decision' must be one of {sorted(ALLOWED_DECISIONS)}")
    if status == "completed" and decision == "pending":
        errors.append("Completed experiments cannot have decision='pending'")
    if status == "frozen" and decision == "accepted":
        errors.append("Frozen (unexecuted) experiments cannot already have decision='accepted'")

    # Step 1 & 2: Split & leakage verification
    split = spec.get("split")
    if not isinstance(split, Mapping):
        errors.append("Field 'split' must be an object")
    else:
        strat = split.get("strategy")
        if not isinstance(strat, str) or not strat.strip():
            errors.append("split.strategy must be a non-empty string")
        n_folds = split.get("n_folds")
        if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 0:
            errors.append("split.n_folds must be a non-negative integer")
        leak_ok = split.get("leakage_checked")
        if not isinstance(leak_ok, bool):
            errors.append("split.leakage_checked must be a boolean")
        elif decision == "accepted" and not leak_ok:
            errors.append("Accepted experiments must have split.leakage_checked=true")

    # Step 1 & 3: Quantitative acceptance gate
    gate = spec.get("acceptance_gate")
    max_gap: float | None = None
    if not isinstance(gate, Mapping):
        errors.append("Field 'acceptance_gate' must be an object")
    else:
        if gate.get("metric") not in ALLOWED_METRICS:
            errors.append(f"acceptance_gate.metric must be one of {sorted(ALLOWED_METRICS)}")
        for k in ("min_delta", "noise_floor_sigma", "max_oof_lb_gap"):
            v = gate.get(k)
            if not _is_finite_number(v) or float(v) <= 0.0:
                errors.append(f"acceptance_gate.{k} must be a positive finite number")
        if _is_finite_number(gate.get("max_oof_lb_gap")):
            max_gap = float(gate["max_oof_lb_gap"])

    # Step 4 & 5: Metrics & OOF/LB overfitting gate
    metrics = spec.get("metrics")
    if not isinstance(metrics, Mapping):
        errors.append("Field 'metrics' must be an object")
    else:
        oof = metrics.get("oof_ba")
        lb = metrics.get("public_lb")
        gap = metrics.get("oof_lb_gap")
        for name, val in (("oof_ba", oof), ("public_lb", lb)):
            if val is not None and (not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0)):
                errors.append(f"metrics.{name} must be null or in [0.0, 1.0]")
        if gap is not None and not _is_finite_number(gap):
            errors.append("metrics.oof_lb_gap must be null or a finite number")
        if oof is not None and lb is not None and _is_finite_number(oof) and _is_finite_number(lb):
            expected_gap = float(oof) - float(lb)
            if gap is None or abs(float(gap) - expected_gap) > 1e-4:
                errors.append(
                    f"metrics.oof_lb_gap ({gap}) does not match oof_ba - public_lb ({expected_gap:.4f})"
                )
            if decision == "accepted" and max_gap is not None and expected_gap > max_gap:
                errors.append(
                    f"Accepted spec violates max_oof_lb_gap: {expected_gap:.4f} > {max_gap:.4f}"
                )

    # Step 5: Negative-result preservation
    if decision == "rejected":
        for field_name in ("root_cause", "lessons_learned"):
            val = spec.get(field_name)
            if not isinstance(val, str) or len(val.strip()) < 12:
                errors.append(
                    f"Rejected spec MUST document '{field_name}' (>= 12 chars) for negative-result preservation"
                )

    # Structural invariants & safe relative artifact references
    invariants = spec.get("invariants")
    if not isinstance(invariants, list) or len(invariants) == 0 or not all(
        isinstance(x, str) and bool(x.strip()) for x in invariants
    ):
        errors.append("Field 'invariants' must be a non-empty list of strings")

    artifacts = spec.get("artifacts")
    if not isinstance(artifacts, list) or not all(_is_safe_rel_path(a) for a in artifacts):
        errors.append("Field 'artifacts' must be a list of safe relative POSIX paths")

    return errors


def validate_spec_file(path: Path | str) -> SpecReport:
    """Load and validate a single JSON experiment specification file."""
    p = Path(path)
    if not p.is_file():
        return SpecReport(
            spec_id=p.stem,
            path=p,
            status="unknown",
            decision="unknown",
            ok=False,
            errors=(f"Spec file does not exist: {p}",),
        )
    raw = p.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_SPEC_BYTES:
        return SpecReport(
            spec_id=p.stem,
            path=p,
            status="unknown",
            decision="unknown",
            ok=False,
            errors=(f"Spec file size out of bounds ({len(raw)} bytes)",),
        )

    def _reject_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: '{k}'")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant not allowed: {tok}")

    try:
        doc = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_dupes,
            parse_constant=_reject_const,
        )
    except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
        return SpecReport(
            spec_id=p.stem,
            path=p,
            status="unknown",
            decision="unknown",
            ok=False,
            errors=(f"Invalid JSON metadata: {exc}",),
        )

    errs = validate_spec_dict(doc, expected_id=p.stem)
    return SpecReport(
        spec_id=str(doc.get("id", p.stem)) if isinstance(doc, Mapping) else p.stem,
        path=p,
        status=str(doc.get("status", "unknown")) if isinstance(doc, Mapping) else "unknown",
        decision=str(doc.get("decision", "unknown")) if isinstance(doc, Mapping) else "unknown",
        ok=len(errs) == 0,
        errors=tuple(errs),
    )


def validate_experiments_dir(experiments_dir: Path | str) -> list[SpecReport]:
    """Validate all `*.json` experiment specs in `experiments_dir` in sorted order."""
    exp_dir = Path(experiments_dir)
    if not exp_dir.is_dir():
        raise SpecValidationError(f"Experiments directory not found: {exp_dir}")
    spec_files = sorted(exp_dir.glob("*.json"))
    if not spec_files:
        raise SpecValidationError(f"No experiment spec JSON files found in: {exp_dir}")
    return [validate_spec_file(p) for p in spec_files]
