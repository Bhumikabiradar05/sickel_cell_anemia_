"""Comprehensive clinical system tests: DB, auth, RBAC, ML inference, review, and PDF."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import VCF_DIR
from src.database import (
    ClinicalDatabase,
    PermissionErrorRole,
    ReviewStatus,
    UserRole,
    hash_password,
    verify_password,
)
from src.inheritance_engine import (
    LabReportInput,
    assess_couple_inheritance,
    interpret_lab_hbb,
    synthetic_demo_couple,
    validate_lab_values,
)
from src.ml_service import (
    DEFAULT_CNN_PATH,
    DEFAULT_XGB_BUNDLE_PATH,
    run_hbb_cnn_inference,
    run_xgboost_severity_inference,
)
from src.pdf_report import build_couple_pdf_report
from src.sequence_encoder import hbb_window
from src.train_model import DataValidationError


def test_password_hashing_and_auth(tmp_path: Path) -> None:
    hashed = hash_password("SecurePass123")
    assert verify_password("SecurePass123", hashed) is True
    assert verify_password("WrongPass", hashed) is False

    db = ClinicalDatabase(tmp_path / "test.db")
    db.ensure_default_users()
    assert db.authenticate("dr_sharma", "Doctor@1234")["role"] == UserRole.DOCTOR.value
    assert db.authenticate("dr_sharma", "bad_password") is None
    assert db.authenticate("nonexistent", "Doctor@1234") is None


def test_lab_validation_rejects_out_of_range_and_sum_gt_105() -> None:
    bad_lab = LabReportInput(HbA_pct=105.0, HbS_pct=-2.0, Hb_gdl=0.5, MCV_fl=200.0)
    errs = validate_lab_values(bad_lab)
    assert len(errs) >= 4

    sum_bad = LabReportInput(HbA_pct=70.0, HbS_pct=45.0)
    assert any("exceeds 105%" in e for e in validate_lab_values(sum_bad))


def test_db_patient_registration_consent_couple_linking_and_isolation(tmp_path: Path) -> None:
    db = ClinicalDatabase(tmp_path / "clin.db")
    db.ensure_default_users()
    admin = db.authenticate("admin", "Admin@1234")
    doc = db.authenticate("dr_sharma", "Doctor@1234")
    gc = db.authenticate("gc_patel", "Counsellor@1234")
    assert admin and doc and gc

    with pytest.raises(ValueError, match="consent"):
        db.upsert_patient(
            doc, patient_id="M1", full_name="Mother 1", age=28,
            biological_role="Mother", consent_recorded=False,
        )

    db.upsert_patient(
        doc, patient_id="M1", full_name="Mother 1", age=28,
        biological_role="Mother", family_history_status="Confirmed carrier", consent_recorded=True,
    )
    db.upsert_patient(
        doc, patient_id="F1", full_name="Father 1", age=30,
        biological_role="Father", family_history_status="Unknown", consent_recorded=True,
    )
    db.create_or_update_case(
        doc, case_id="CASE_1", mother_patient_id="M1", father_patient_id="F1",
        pathway="pregnant", gestational_age_weeks=14.0, previous_pregnancies=1, previous_affected_children=0,
    )

    # Create a PatientReadOnly user bound to CASE_1 and confirm strict isolation from CASE_2
    db.upsert_patient(doc, patient_id="M2", full_name="Mother 2", age=26, biological_role="Mother", consent_recorded=True)
    db.upsert_patient(doc, patient_id="F2", full_name="Father 2", age=27, biological_role="Father", consent_recorded=True)
    db.create_or_update_case(doc, case_id="CASE_2", mother_patient_id="M2", father_patient_id="F2", pathway="planning")

    db.create_user(admin["username"], admin["role"], "pt_case1", "Patient Case 1", UserRole.PATIENT_READ_ONLY, "Pass@1234", assigned_case_id="CASE_1")
    pt = db.authenticate("pt_case1", "Pass@1234")
    assert pt is not None
    assert [c["case_id"] for c in db.list_cases(pt)] == ["CASE_1"]
    with pytest.raises(PermissionErrorRole):
        db.get_case_bundle(pt, "CASE_2")
    with pytest.raises(PermissionErrorRole):
        db.upsert_patient(pt, patient_id="M3", full_name="Blocked", age=25, biological_role="Mother", consent_recorded=True)

    # Admin cannot sign off clinical assessments; only Doctor / GeneticCounsellor can
    with pytest.raises(PermissionErrorRole):
        db.review_and_sign_off_case(
            admin, case_id="CASE_1", review_status=ReviewStatus.APPROVED,
            clinical_notes="ok", counselling_notes="ok", further_testing_notes="", sign_off=True,
        )

    # Cannot sign off without Approved status
    with pytest.raises(ValueError, match="Approved"):
        db.review_and_sign_off_case(
            gc, case_id="CASE_1", review_status=ReviewStatus.REQUIRES_FURTHER_TESTING,
            clinical_notes="Needs repeat HPLC", counselling_notes="Discussed", further_testing_notes="Repeat HbA2", sign_off=True,
        )

    # Doctor approves and signs off cleanly
    db.review_and_sign_off_case(
        doc, case_id="CASE_1", review_status=ReviewStatus.APPROVED,
        clinical_notes="Verified AS x AS", counselling_notes="CVS/amnio options discussed",
        further_testing_notes="Offer referral", sign_off=True,
    )
    bundle = db.get_case_bundle(doc, "CASE_1")
    assert bundle["case"]["signed_off"] == 1
    assert bundle["case"]["reviewer_username"] == "dr_sharma"

    # Backup & audit logs
    bpath = db.backup_database(admin, tmp_path / "backup.db")
    assert bpath.is_file() and bpath.stat().st_size > 0
    logs = db.get_audit_logs(admin["role"], limit=50)
    assert any(l["action"] == "SIGN_OFF_CASE" for l in logs)


def test_ml_inference_errors_and_real_models(tmp_path: Path) -> None:
    # Missing model error handling
    with pytest.raises(FileNotFoundError):
        run_xgboost_severity_inference(
            {"rs334": 2, "rs33930165": 0, "rs1427407": 0, "rs766432": 0, "rs9399137": 0},
            {"HbF_pct": 10.0, "Hb_gdl": 9.0, "MCV_fl": 90.0, "retic_pct": 4.0},
            bundle_path=tmp_path / "missing.joblib",
        )
    with pytest.raises(FileNotFoundError):
        run_hbb_cnn_inference(hbb_window("A"), cnn_path=tmp_path / "missing.pt")

    if DEFAULT_XGB_BUNDLE_PATH.is_file():
        with pytest.raises(DataValidationError):
            run_xgboost_severity_inference(
                {"rs334": 2, "rs33930165": None, "rs1427407": 0, "rs766432": 0, "rs9399137": 0},
                {"HbF_pct": 10.0, "Hb_gdl": 9.0, "MCV_fl": 90.0, "retic_pct": 4.0},
            )
        out = run_xgboost_severity_inference(
            {"rs334": 2, "rs33930165": 0, "rs1427407": 2, "rs766432": 2, "rs9399137": 1},
            {"HbF_pct": 21.0, "Hb_gdl": 9.6, "MCV_fl": 96.0, "retic_pct": 5.0},
            shap_out_path=tmp_path / "shap.png",
        )
        assert out["prediction"]["final_class"] == 2
        assert "xgboost (calibrated=" in out["model_version"]
        assert "shap" in out and (tmp_path / "shap.png").is_file()

    if DEFAULT_CNN_PATH.is_file():
        with pytest.raises(ValueError):
            run_hbb_cnn_inference("ACGT")  # wrong length
        res_cnn = run_hbb_cnn_inference(hbb_window("S"))
        assert res_cnn["in_channels"] == 12
        assert 0.0 <= res_cnn["pathogenicity_score"] <= 1.0


def test_full_case_to_19_section_pdf(tmp_path: Path) -> None:
    db = ClinicalDatabase(tmp_path / "full.db")
    db.ensure_default_users()
    doc = db.authenticate("dr_sharma", "Doctor@1234")
    assert doc is not None
    demo = synthetic_demo_couple()
    res = assess_couple_inheritance(demo)

    db.upsert_patient(doc, patient_id="M1", full_name="Demo Mother", age=27, biological_role="Mother", consent_recorded=True)
    db.upsert_patient(doc, patient_id="F1", full_name="Demo Father", age=29, biological_role="Father", consent_recorded=True)
    db.create_or_update_case(doc, case_id="CASE_PDF", mother_patient_id="M1", father_patient_id="F1", pathway="pregnant", gestational_age_weeks=12.0)

    pdf = build_couple_pdf_report(
        res,
        case_record=db.get_case_bundle(doc, "CASE_PDF")["case"],
        mother_lab=demo.mother.lab.to_dict() if demo.mother.lab else None,
        father_lab=demo.father.lab.to_dict() if demo.father.lab else None,
    )
    assert pdf.startswith(b"%PDF-")
    rep_id = db.record_report_export(doc, case_id="CASE_PDF", review_status="Draft / Pending Review", pdf_bytes=pdf)
    assert rep_id >= 1


def test_xgboost_model_version_fallback_without_calibration_attr(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from src import ml_service
    from src.config import FEATURE_COLUMNS, SEVERITY_LABELS
    from src.model_types import ModelBundle

    class _DummyCalibrated:
        def predict_proba(self, X):
            return np.array([[0.05, 0.05, 0.8, 0.1]])

    bundle = ModelBundle(
        raw_model=None,
        calibrated_model=_DummyCalibrated(),
        feature_columns=FEATURE_COLUMNS,
        class_labels=dict(SEVERITY_LABELS),
        backend="xgboost",
        metadata={},
    )
    monkeypatch.setattr(ml_service, "load_bundle", lambda _path: bundle)
    out = run_xgboost_severity_inference(
        {"rs334": 2, "rs33930165": 0, "rs1427407": 2, "rs766432": 2, "rs9399137": 1},
        {"HbF_pct": 21.0, "Hb_gdl": 9.6, "MCV_fl": 96.0, "retic_pct": 5.0},
    )
    assert out["model_version"] == "xgboost (calibrated=calibrated)"
