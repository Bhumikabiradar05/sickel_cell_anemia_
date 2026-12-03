"""FastAPI backend: ``/health``, ``/analyze-vcf``, ``/parental-risk``.

Thin HTTP wrapper around the existing library code (:mod:`src.vcf_parser`,
:mod:`src.train_model`). No business logic lives here: every endpoint parses
its input, calls the library, and serialises the result.

Run with::

    uvicorn src.api:app --reload --port 8000

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.** Every response carries the
   disclaimer. This API is not authenticated and must not be exposed to the
   public internet as-is.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import DISCLAIMER, MODELS_DIR, PANEL_RSIDS
from .train_model import DataValidationError, ModelBundle, load_bundle, predict_patient
from .vcf_parser import (
    GenotypeConsistencyError,
    InsufficientDataError,
    VCFError,
    compute_offspring_risk,
    interpret_parsed,
    parse_vcf_bytes,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sickle Cell Genetic Risk Assessment API",
    description=DISCLAIMER,
    version="0.1.0",
)

MODEL_PATH = MODELS_DIR / "severity_bundle.joblib"


@lru_cache(maxsize=1)
def _get_bundle() -> ModelBundle | None:
    """Load the trained model bundle once per process; ``None`` if not trained yet."""
    try:
        return load_bundle(MODEL_PATH)
    except FileNotFoundError:
        logger.warning("No trained model at %s; /analyze-vcf will run genetics-only.", MODEL_PATH)
        return None


class LabValues(BaseModel):
    """Haematological biomarkers required for an ML severity estimate."""

    HbF_pct: float = Field(..., ge=0, le=100, description="Fetal haemoglobin, percent")
    Hb_gdl: float = Field(..., ge=3, le=22, description="Total haemoglobin, g/dL")
    MCV_fl: float = Field(..., ge=40, le=130, description="Mean corpuscular volume, fL")
    retic_pct: float = Field(..., ge=0, le=60, description="Reticulocyte count, percent")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    disclaimer: str


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check: whether the service is up and whether a trained model is loaded."""
    return HealthResponse(status="ok", model_loaded=_get_bundle() is not None, disclaimer=DISCLAIMER)


def _parse_upload(upload_bytes: bytes, filename: str) -> Any:
    try:
        return parse_vcf_bytes(upload_bytes, source=filename)
    except VCFError as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse VCF '{filename}': {exc}") from exc


@app.post("/analyze-vcf")
async def analyze_vcf(
    vcf_file: UploadFile = File(..., description="A .vcf or .vcf.gz file for one patient"),
    HbF_pct: float = Form(..., ge=0, le=100),
    Hb_gdl: float = Form(..., ge=3, le=22),
    MCV_fl: float = Form(..., ge=40, le=130),
    retic_pct: float = Form(..., ge=0, le=60),
) -> JSONResponse:
    """Analyse one patient: VCF genetics + lab values -> clinical interpretation (+ ML if trained).

    Always returns the deterministic ACMG/Mendelian interpretation. If a trained
    model bundle is present, also returns the guardrail-constrained ML severity
    estimate; otherwise ``ml_prediction`` is ``null`` and ``note`` explains why.
    """
    raw = await vcf_file.read()
    parsed = _parse_upload(raw, vcf_file.filename or "<upload>")
    interpretation = interpret_parsed(parsed)
    response: dict[str, Any] = {
        "sample_id": parsed.sample_id,
        "qc_summary": parsed.qc_summary(),
        "clinical_interpretation": interpretation.to_dict(),
        "ml_prediction": None,
        "note": None,
        "disclaimer": DISCLAIMER,
    }

    bundle = _get_bundle()
    if bundle is None:
        response["note"] = "No trained model bundle found; returning genetics-only result."
        return JSONResponse(response)

    dosages = parsed.dosages(usable_only=True)
    if any(dosages.get(r) is None for r in PANEL_RSIDS):
        response["note"] = (
            "One or more panel loci failed QC or were absent, so an ML feature row cannot be "
            "built; returning genetics-only result. See qc_summary.failed_loci."
        )
        return JSONResponse(response)

    labs = {"HbF_pct": HbF_pct, "Hb_gdl": Hb_gdl, "MCV_fl": MCV_fl, "retic_pct": retic_pct}
    try:
        response["ml_prediction"] = predict_patient(bundle, dosages, labs)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse(response)


@app.post("/parental-risk")
async def parental_risk(
    parent1_vcf: UploadFile = File(..., description="VCF for parent 1"),
    parent2_vcf: UploadFile = File(..., description="VCF for parent 2"),
) -> JSONResponse:
    """Exact Mendelian + polygenic offspring risk for a couple, from two VCFs."""
    raw1, raw2 = await parent1_vcf.read(), await parent2_vcf.read()
    p1 = _parse_upload(raw1, parent1_vcf.filename or "<parent1>")
    p2 = _parse_upload(raw2, parent2_vcf.filename or "<parent2>")
    try:
        risk = compute_offspring_risk(p1.dosages(usable_only=True), p2.dosages(usable_only=True))
    except InsufficientDataError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GenotypeConsistencyError as exc:
        raise HTTPException(status_code=422, detail=f"Impossible genotype: {exc}") from exc
    return JSONResponse(
        {
            "parent1": {"sample_id": p1.sample_id, "qc_summary": p1.qc_summary()},
            "parent2": {"sample_id": p2.sample_id, "qc_summary": p2.qc_summary()},
            "offspring_risk": risk.to_dict(),
            "disclaimer": DISCLAIMER,
        }
    )
