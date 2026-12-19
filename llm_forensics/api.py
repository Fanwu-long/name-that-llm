"""Lightweight FastAPI microservice for zero-GPU LLM text forensics & Sinkhorn calibration.

Install optional web extras via ``pip install -e ".[web]"`` and launch with:
    llm-forensics serve --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

from typing import Any

import numpy as np

from llm_forensics import LABELS, __version__
from llm_forensics.calibration.prompt_grouping import solve_injective_group
from llm_forensics.calibration.sinkhorn import sinkhorn_balance
from llm_forensics.readers.stylometry import inspect_passage_forensics


def create_app() -> Any:
    """Create the FastAPI app lazily so core CPU package needs zero web dependencies."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class InspectRequest(BaseModel):
        text: str = Field(..., min_length=1, max_length=200_000)

    class CalibrateRequest(BaseModel):
        probs: list[list[float]]
        iters: int = Field(default=100, ge=1, le=1000)
        damping: float = Field(default=0.15, ge=0.0, lt=1.0)
        injective_assign: bool = False

    app = FastAPI(
        title="LLM Forensics & Optimal-Transport Attribution API",
        version=__version__,
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "num_labels": len(LABELS)}

    @app.post("/api/forensics/inspect")
    def inspect_text(req: InspectRequest) -> dict[str, Any]:
        return inspect_passage_forensics(req.text)

    @app.post("/api/forensics/calibrate")
    def calibrate_posteriors(req: CalibrateRequest) -> dict[str, Any]:
        try:
            mat = np.asarray(req.probs, dtype=np.float64)
            balanced = sinkhorn_balance(mat, iters=req.iters, damping=req.damping)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resp: dict[str, Any] = {
            "shape": list(balanced.shape),
            "column_marginals": [round(float(v), 6) for v in balanced.mean(axis=0)],
            "balanced_probs": [[round(float(v), 6) for v in row] for row in balanced],
        }
        if req.injective_assign:
            try:
                lp = np.log(np.clip(balanced, 1e-12, 1.0))
                assigned, total = solve_injective_group(lp, allow_overflow=True)
                resp["assigned_classes"] = [int(c) for c in assigned]
                resp["total_logp"] = round(float(total), 6)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return resp

    return app
