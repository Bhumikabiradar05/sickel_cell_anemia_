"""End-to-end API and tabular training pipeline tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from src import train_model
from src.api import app
from src.config import COHORT_DIR, FEATURE_COLUMNS, LEAKAGE_COLUMNS, VCF_DIR


def test_api_health() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_loaded"], bool)
    assert "PROTOTYPE" in body["disclaimer"]


def test_api_analyze_vcf_compensated_hbss() -> None:
    labs_doc = json.loads((VCF_DIR / "patient_labs.json").read_text(encoding="utf-8"))
    labs = labs_doc["profiles"]["compensated_HbSS_protective"]["labs"]
    vcf_bytes = (VCF_DIR / "compensated_HbSS_protective.vcf").read_bytes()

    with TestClient(app) as client:
        resp = client.post(
            "/analyze-vcf",
            files={"vcf_file": ("compensated_HbSS_protective.vcf", vcf_bytes, "text/plain")},
            data={k: str(v) for k, v in labs.items()},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["sample_id"] == "PT_COMP_SS"
    assert body["clinical_interpretation"]["diplotype"] == "SS"
    ml_pred = body["ml_prediction"]
    assert ml_pred is not None
    assert ml_pred["final_class"] in (2, 3)
    assert ml_pred["final_class"] == 2
    guardrail = ml_pred["guardrail"]
    assert {"overridden", "withheld", "reason", "expected_range"} <= set(guardrail.keys())
    assert guardrail["expected_range"] == [2, 3]


def test_api_parental_risk_as_x_as() -> None:
    mom_bytes = (VCF_DIR / "parent_mother_HbAS.vcf").read_bytes()
    dad_bytes = (VCF_DIR / "parent_father_HbAS.vcf").read_bytes()

    with TestClient(app) as client:
        resp = client.post(
            "/parental-risk",
            files={
                "parent1_vcf": ("parent_mother_HbAS.vcf", mom_bytes, "text/plain"),
                "parent2_vcf": ("parent_father_HbAS.vcf", dad_bytes, "text/plain"),
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    off = body["offspring_risk"]
    assert off["parent1_diplotype"] == "AS"
    assert off["parent2_diplotype"] == "AS"
    assert off["p_sickle_cell_disease"] == 0.25


def test_train_model_hgb_on_500_row_real_hybrid_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort_path = COHORT_DIR / "real_hybrid_cohort.csv"
    df = pd.read_csv(cohort_path)
    slice_df, _ = train_test_split(
        df, train_size=500, stratify=df["severity_class"], random_state=42
    )
    assert len(slice_df) == 500
    slice_csv = tmp_path / "hybrid_500.csv"
    slice_df.to_csv(slice_csv, index=False)

    X, _ = train_model.load_cohort(slice_csv)
    assert tuple(X.columns) == FEATURE_COLUMNS
    assert set(X.columns).isdisjoint(set(LEAKAGE_COLUMNS))

    tmp_reports = tmp_path / "reports"
    out_bundle = tmp_path / "hgb_bundle.joblib"
    monkeypatch.setattr(train_model, "REPORTS_DIR", tmp_reports)

    rc = train_model.main(
        [
            "--cohort", str(slice_csv),
            "--backend", "hgb",
            "--cv-folds", "3",
            "--out", str(out_bundle),
            "--skip-shap",
        ]
    )
    assert rc == 0
    assert out_bundle.is_file()

    bundle = train_model.load_bundle(out_bundle)
    assert bundle.backend == "hgb"
    assert tuple(bundle.feature_columns) == FEATURE_COLUMNS
    assert set(bundle.feature_columns).isdisjoint(set(LEAKAGE_COLUMNS))

    metrics = json.loads((tmp_reports / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["backend"] == "hgb"
    assert "guardrail_audit" in metrics
    assert {
        "n_overridden",
        "n_withheld",
        "accuracy_before_guardrail",
        "accuracy_after_guardrail",
    } <= set(metrics["guardrail_audit"].keys())
