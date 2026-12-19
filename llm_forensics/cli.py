"""Unified command-line interface for `llm-forensics`.

Subcommands:
- `check-specs`: Validate all experiment specs under `experiments/` via the 6-step SDD gate.
- `demo-calibrate`: Run an offline CPU demonstration of Sinkhorn balancing, injective prompt-group
  assignment, typographic invariants, and 54-dim tag-difference features.
- `train-gemini4`: Launch (or `--dry-run` inspect) the RTX 5070 Ti Gemini-4 Class-Tagged QLoRA run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from llm_forensics import LABELS, __version__
from llm_forensics.calibration.prompt_grouping import solve_injective_group
from llm_forensics.calibration.sinkhorn import sinkhorn_balance
from llm_forensics.governance.spec_gate import SpecValidationError, validate_experiments_dir
from llm_forensics.readers.class_tagged_lm import (
    TrainConfig,
    extract_tag_diff_features,
    train_gemini4_pipeline,
)
from llm_forensics.readers.stylometry import (
    detect_typographic_invariants,
    inspect_passage_forensics,
)


def _default_experiments_dir() -> Path:
    cwd_exp = Path.cwd() / "experiments"
    if cwd_exp.is_dir():
        return cwd_exp
    return Path(__file__).resolve().parents[1] / "experiments"


def _cmd_check_specs(args: argparse.Namespace) -> int:
    exp_dir = Path(args.experiments_dir) if args.experiments_dir else _default_experiments_dir()
    try:
        reports = validate_experiments_dir(exp_dir)
    except SpecValidationError as exc:
        print(f"[spec-gate] ERROR: {exc}", file=sys.stderr)
        return 1

    all_ok = True
    print(f"LLM Forensics Spec Gate v{__version__} | directory={exp_dir}")
    print("-" * 78)
    for rep in reports:
        badge = "PASS" if rep.ok else "FAIL"
        print(f"  [{badge}] {rep.spec_id:<36} status={rep.status:<10} decision={rep.decision}")
        for err in rep.errors:
            print(f"         -> {err}")
        all_ok = all_ok and rep.ok
    print("-" * 78)
    passed = sum(1 for r in reports if r.ok)
    print(f"Summary: {passed}/{len(reports)} specs passed.")
    return 0 if all_ok else 1


def _cmd_demo_calibrate(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    n_classes = len(LABELS)
    n_samples = max(n_classes, int(args.samples))

    # Build skewed synthetic posteriors to demonstrate Sinkhorn macro-recall alignment.
    class_bias = np.linspace(-1.4, 1.4, n_classes)
    raw_logits = rng.normal(0.0, 1.2, size=(n_samples, n_classes)) + class_bias[None, :]
    shifted = raw_logits - raw_logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)

    uniform = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    l1_before = float(np.abs(probs.mean(axis=0) - uniform).sum())
    balanced = sinkhorn_balance(probs, target_prior=uniform, iters=args.iters, damping=args.damping)
    l1_after = float(np.abs(balanced.mean(axis=0) - uniform).sum())

    # Exact injective prompt-group DP on an 18-passage panel
    panel_lp = np.log(np.clip(balanced[:n_classes], 1e-12, 1.0))
    assigned, total_score = solve_injective_group(panel_lp)

    # Sample typographic invariants & 54-dim Class-Tagged LM features
    sample_text = "Here is a careful answer : notice the \u201ccurly quotes\u201d \u2014 unmistakably stylized!"
    typo = detect_typographic_invariants(sample_text)
    syn_lp = rng.normal(-2.0, 0.3, size=(4, 96))
    syn_lp[2] += 0.25
    feats54 = extract_tag_diff_features(syn_lp)

    summary = {
        "n_samples": n_samples,
        "n_classes": n_classes,
        "sinkhorn_l1_to_uniform_before": round(l1_before, 6),
        "sinkhorn_l1_to_uniform_after": round(l1_after, 6),
        "injective_panel_unique_classes": int(len(np.unique(assigned))),
        "injective_panel_total_logp": round(total_score, 4),
        "tag_diff_feature_dim": int(feats54.shape[0]),
        "sample_typographic_invariants": {k: round(v, 4) for k, v in typo.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        text = str(args.text or "")
    if not text.strip():
        print("Provide non-empty --text or --file to inspect.", file=sys.stderr)
        return 2
    report = inspect_passage_forensics(text)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        print("Install web extras first: pip install -e '.[web]'", file=sys.stderr)
        raise SystemExit(2) from exc
    from llm_forensics.api import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def _cmd_train_gemini4(args: argparse.Namespace) -> int:
    cfg = TrainConfig(
        base_model=Path(args.base_model),
        pool_path=Path(args.pool_path),
        train_csv=Path(args.train_csv),
        oof_27b_path=Path(args.oof_27b),
        out_dir=Path(args.out_dir),
        max_len=args.max_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "config": cfg.to_dict()}, indent=2))
        return 0
    result = train_gemini4_pipeline(cfg)
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-forensics",
        description="LLM Forensics & Attribution CLI (spec gate, calibration demo, Gemini-4 QLoRA).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check-specs", help="Validate all experiment specs in experiments/.")
    p_check.add_argument(
        "--experiments-dir",
        type=str,
        default=None,
        help="Path to experiments directory (defaults to ./experiments).",
    )
    p_check.set_defaults(func=_cmd_check_specs)

    p_demo = sub.add_parser("demo-calibrate", help="Run CPU calibration & forensic feature demo.")
    p_demo.add_argument("--samples", type=int, default=90, help="Synthetic sample count (>= 18).")
    p_demo.add_argument("--iters", type=int, default=100, help="Sinkhorn iterations.")
    p_demo.add_argument("--damping", type=float, default=0.15, help="Sinkhorn step damping.")
    p_demo.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    p_demo.set_defaults(func=_cmd_demo_calibrate)

    p_ins = sub.add_parser("inspect", help="Extract 22-D AI typographic & structural forensic report for any passage.")
    src_grp = p_ins.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--text", type=str, help="Inline text passage to audit")
    src_grp.add_argument("--file", type=str, help="UTF-8 text file path to audit")
    p_ins.set_defaults(func=_cmd_inspect)

    p_srv = sub.add_parser("serve", help="Launch lightweight FastAPI forensics & calibration microservice.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.set_defaults(func=_cmd_serve)

    defaults = TrainConfig()
    p_train = sub.add_parser("train-gemini4", help="Train leak-free Gemini-4 Class-Tagged QLoRA.")
    p_train.add_argument("--base-model", type=str, default=str(defaults.base_model))
    p_train.add_argument("--pool-path", type=str, default=str(defaults.pool_path))
    p_train.add_argument("--train-csv", type=str, default=str(defaults.train_csv))
    p_train.add_argument("--oof-27b", type=str, default=str(defaults.oof_27b_path))
    p_train.add_argument("--out-dir", type=str, default=str(defaults.out_dir))
    p_train.add_argument("--max-len", type=int, default=defaults.max_len)
    p_train.add_argument("--lora-r", type=int, default=defaults.lora_r)
    p_train.add_argument("--lora-alpha", type=int, default=defaults.lora_alpha)
    p_train.add_argument("--epochs", type=int, default=defaults.epochs)
    p_train.add_argument("--lr", type=float, default=defaults.lr)
    p_train.add_argument("--seed", type=int, default=defaults.seed)
    p_train.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved TrainConfig JSON without loading weights or GPU.",
    )
    p_train.set_defaults(func=_cmd_train_gemini4)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
