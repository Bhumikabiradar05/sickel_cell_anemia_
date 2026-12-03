"""Sickle Cell Clinical Assessment & Genetic Counselling System (Streamlit UI).

Operational decision-support interface for haematologists, genetic counsellors,
obstetricians, and couples (supervised clinical use; not clinically validated
for autonomous diagnosis).

Run with::

    python -m streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPORTS_DIR, VCF_DIR
from src.database import (
    ClinicalDatabase,
    PermissionErrorRole,
    ReviewStatus,
    UserRole,
)
from src.inheritance_engine import (
    CoupleInheritanceResult,
    CoupleInput,
    EvidenceStatus,
    LabReportInput,
    ParentInput,
    assess_couple_inheritance,
    interpret_lab_hbb,
    parse_lab_csv_bytes,
    validate_lab_values,
)
from src.ml_service import (
    DEFAULT_CNN_PATH,
    DEFAULT_XGB_BUNDLE_PATH,
    load_tabular_metrics,
    run_hbb_cnn_inference,
    run_xgboost_severity_inference,
)
from src.pdf_report import build_couple_pdf_report
from src.train_model import DataValidationError
from src.vcf_parser import VCFError, interpret_parsed, parse_vcf_bytes

st.set_page_config(
    page_title="Sickle Cell Clinical Assessment & Genetic Counselling",
    layout="wide",
)

_STATUS_BADGE = {
    EvidenceStatus.CONFIRMED_GENETIC: "Confirmed by genetic testing",
    EvidenceStatus.CONFIRMED_LAB: "Confirmed by laboratory testing",
    EvidenceStatus.PROVISIONAL: "Provisionally interpreted",
    EvidenceStatus.REPORTED_FAMILY_HISTORY: "Reported family history",
    EvidenceStatus.INCOMPLETE: "Incomplete evidence",
    EvidenceStatus.CONFLICTING: "Conflicting evidence (Specialist review required)",
    EvidenceStatus.REQUIRES_SPECIALIST_REVIEW: "Requires specialist review",
}


@st.cache_resource
def _get_db() -> ClinicalDatabase:
    db = ClinicalDatabase()
    db.ensure_default_users()
    return db


def _banner() -> None:
    st.info(
        "**Clinical Decision-Support System:** Intended for supervised clinical risk assessment, "
        "genetic counselling support, and inheritance analysis by qualified healthcare professionals. "
        "Does not replace confirmatory diagnostic testing or independent medical judgement."
    )


def _reconstruct_case_assessment(bundle: dict[str, Any]) -> CoupleInheritanceResult:
    """Reconstruct CoupleInput from latest saved DB records and run inheritance assessment."""
    case = bundle["case"]
    mother = bundle["mother"] or {}
    father = bundle["father"] or {}

    def _latest_lab(pid: str) -> LabReportInput | None:
        for rec in bundle["lab_records"]:
            if rec["patient_id"] == pid:
                p = json.loads(rec["payload_json"])
                allowed = set(LabReportInput.__dataclass_fields__.keys())
                return LabReportInput(**{k: v for k, v in p.items() if k in allowed})
        return None

    def _latest_vcf_dosages_and_interp(pid: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        for rec in bundle["vcf_records"]:
            if rec["patient_id"] == pid:
                return json.loads(rec["usable_dosages_json"]), json.loads(rec["interpretation_json"])
        return None, None

    # Build ParentInput from saved lab + (for VCF) attach synthetic minimal status note via ParentEvidenceAssessment
    # Because vcf_records store interpreted QC & dosages, use lab + VCF reconciliation helper cleanly:
    m_lab = _latest_lab(case["mother_patient_id"])
    f_lab = _latest_lab(case["father_patient_id"])
    m_vcf_dos, m_vcf_int = _latest_vcf_dosages_and_interp(case["mother_patient_id"])
    f_vcf_dos, f_vcf_int = _latest_vcf_dosages_and_interp(case["father_patient_id"])

    # Create lightweight VCF text only when stored VCF dosages exist, OR reconcile directly:
    m_in = ParentInput(
        role="Mother",
        parent_id=case["mother_patient_id"],
        age=mother.get("age"),
        family_history_status=mother.get("family_history_status", "Unknown"),
        family_history_notes=mother.get("family_history_notes", ""),
        lab=m_lab,
    )
    f_in = ParentInput(
        role="Father",
        parent_id=case["father_patient_id"],
        age=father.get("age"),
        family_history_status=father.get("family_history_status", "Unknown"),
        family_history_notes=father.get("family_history_notes", ""),
        lab=f_lab,
    )
    res = assess_couple_inheritance(
        CoupleInput(
            couple_id=case["case_id"],
            pathway=case["pathway"],
            gestational_age_weeks=case.get("gestational_age_weeks"),
            previous_pregnancies=int(case.get("previous_pregnancies", 0)),
            previous_affected_children=int(case.get("previous_affected_children", 0)),
            mother=m_in,
            father=f_in,
            is_synthetic_demo=False,
        )
    )
    # If VCF records are saved in DB, reconcile stored VCF HBB genotype against lab cleanly
    if m_vcf_dos is not None or f_vcf_dos is not None:
        res = _overlay_saved_vcf_evidence(res, case, mother, father, m_lab, f_lab, m_vcf_dos, m_vcf_int, f_vcf_dos, f_vcf_int)
    return res


def _overlay_saved_vcf_evidence(
    base_res: CoupleInheritanceResult,
    case: dict[str, Any],
    mother: dict[str, Any],
    father: dict[str, Any],
    m_lab: LabReportInput | None,
    f_lab: LabReportInput | None,
    m_vcf_dos: dict[str, Any] | None,
    m_vcf_int: dict[str, Any] | None,
    f_vcf_dos: dict[str, Any] | None,
    f_vcf_int: dict[str, Any] | None,
) -> CoupleInheritanceResult:
    """Re-run assess_couple_inheritance using minimal in-memory VCF reconstructed from DB QC dosages."""
    from src.config import PANEL

    def _dosages_to_vcf_bytes(pid: str, dos: dict[str, Any] | None) -> tuple[bytes | None, str]:
        if dos is None:
            return None, ""
        lines = [
            "##fileformat=VCFv4.2",
            "##reference=GRCh38",
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read Depth">',
            '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + pid,
        ]
        for spec in PANEL:
            d = dos.get(spec.rsid)
            if d is None:
                gt = "./."
            elif int(d) == 0:
                gt = "0/0"
            elif int(d) == 1:
                gt = "0/1"
            else:
                gt = "1/1"
            lines.append(
                f"chr{spec.chrom}\t{spec.pos}\t{spec.rsid}\t{spec.ref}\t{spec.alt}\t60\tPASS\t.\tGT:DP:GQ\t{gt}:40:99"
            )
        return ("\n".join(lines) + "\n").encode("utf-8"), f"{pid}_stored.vcf"

    mv_bytes, mv_name = _dosages_to_vcf_bytes(case["mother_patient_id"], m_vcf_dos)
    fv_bytes, fv_name = _dosages_to_vcf_bytes(case["father_patient_id"], f_vcf_dos)
    return assess_couple_inheritance(
        CoupleInput(
            couple_id=case["case_id"],
            pathway=case["pathway"],
            gestational_age_weeks=case.get("gestational_age_weeks"),
            previous_pregnancies=int(case.get("previous_pregnancies", 0)),
            previous_affected_children=int(case.get("previous_affected_children", 0)),
            mother=ParentInput(
                role="Mother",
                parent_id=case["mother_patient_id"],
                age=mother.get("age"),
                family_history_status=mother.get("family_history_status", "Unknown"),
                family_history_notes=mother.get("family_history_notes", ""),
                lab=m_lab,
                vcf_bytes=mv_bytes,
                vcf_filename=mv_name,
            ),
            father=ParentInput(
                role="Father",
                parent_id=case["father_patient_id"],
                age=father.get("age"),
                family_history_status=father.get("family_history_status", "Unknown"),
                family_history_notes=father.get("family_history_notes", ""),
                lab=f_lab,
                vcf_bytes=fv_bytes,
                vcf_filename=fv_name,
            ),
            is_synthetic_demo=False,
        )
    )


def _login_gate(db: ClinicalDatabase) -> dict[str, Any] | None:
    user = st.session_state.get("auth_user")
    if user is not None:
        st.sidebar.success(f"Signed in: **{user['full_name']}** (`{user['role']}`)")
        if st.sidebar.button("Sign out"):
            st.session_state["auth_user"] = None
            st.rerun()
        return user

    st.title("Sickle Cell Clinical Assessment & Genetic Counselling System")
    _banner()
    st.subheader("Authorised Clinical Login")
    with st.form("login_form"):
        uname = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        submit = st.form_submit_button("Sign in", type="primary")
        if submit:
            authed = db.authenticate(uname, pwd)
            if authed is None:
                st.error("Invalid username or password.")
            else:
                st.session_state["auth_user"] = authed
                st.rerun()
    if os.environ.get("SHOW_CLINICAL_ACCESS_GUIDE", "true").lower() in ("1", "true", "yes"):
        with st.expander("Authorised Role Access Guide"):
            st.markdown(
                "Sign in using your assigned clinical credentials (`Administrator`, `Doctor`, "
                "`GeneticCounsellor`, or `PatientReadOnly`). Contact your system administrator "
                "for initial account credentials or password rotation."
            )
    return None


def _select_active_case(db: ClinicalDatabase, user: dict[str, Any]) -> str | None:
    cases = db.list_cases(user)
    if not cases:
        return None
    case_ids = [c["case_id"] for c in cases]
    default_idx = 0
    if st.session_state.get("active_case_id") in case_ids:
        default_idx = case_ids.index(st.session_state["active_case_id"])
    selected = st.sidebar.selectbox("Active Case ID", case_ids, index=default_idx)
    st.session_state["active_case_id"] = selected
    return selected


def _section_dashboard(db: ClinicalDatabase, user: dict[str, Any]) -> None:
    st.title("1. Clinical Dashboard")
    _banner()
    cases = db.list_cases(user)

    total = len(cases)
    awaiting = sum(1 for c in cases if c["review_status"] == ReviewStatus.DRAFT.value)
    completed = sum(1 for c in cases if c["review_status"] == ReviewStatus.APPROVED.value and c["signed_off"])
    incomplete = 0
    conflicts = 0
    rows: list[dict[str, Any]] = []
    reminders: list[str] = []

    for c in cases:
        bundle = db.get_case_bundle(user, c["case_id"])
        res = _reconstruct_case_assessment(bundle)
        if res.mother_assessment.conflict_detected or res.father_assessment.conflict_detected:
            conflicts += 1
        if not res.calculable:
            incomplete += 1
            reminders.append(f"Case `{c['case_id']}`: {res.status_summary}")
        if c["pathway"] == "pregnant" and not c["signed_off"]:
            reminders.append(f"Prenatal case `{c['case_id']}` (GA {c.get('gestational_age_weeks') or '?'} wks) awaits clinical sign-off.")
        rows.append(
            {
                "Case ID": c["case_id"],
                "Pathway": "Pregnant" if c["pathway"] == "pregnant" else "Preconception",
                "Mother": f"Hb{res.mother_assessment.established_diplotype}" if res.mother_assessment.established_diplotype else res.mother_assessment.status.value,
                "Father": f"Hb{res.father_assessment.established_diplotype}" if res.father_assessment.established_diplotype else res.father_assessment.status.value,
                "Review Status": c["review_status"],
                "Signed Off": "Yes" if c["signed_off"] else "No",
                "Updated": c["updated_at"],
            }
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Registered Cases", total)
    c2.metric("Awaiting Review", awaiting)
    c3.metric("Completed & Signed Off", completed)
    c4.metric("Incomplete / Withheld", incomplete)
    c5.metric("Conflicting Evidence", conflicts)

    if rows:
        st.subheader("Registered Clinical Cases")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No registered cases in database yet. Register a patient case in **2. Patient Case Management**.")

    if reminders:
        st.subheader("Follow-Up & Review Reminders")
        for r in reminders:
            st.markdown(f"- {r}")


def _section_patient_couple_mgmt(db: ClinicalDatabase, user: dict[str, Any]) -> None:
    st.title("2. Patient Case Management")
    _banner()
    if user["role"] == UserRole.PATIENT_READ_ONLY.value:
        st.info("Read-only access: Patient accounts cannot register or edit records.")
        return

    with st.form("register_couple_form"):
        st.subheader("Case & Pregnancy Context")
        c1, c2, c3, c4 = st.columns(4)
        case_id = c1.text_input("Unique Case ID", value="CASE_2026_001")
        pathway_lbl = c2.radio("Workflow", ["Preconception counselling", "Pregnancy risk assessment"], horizontal=True)
        prev_preg = c3.number_input("Previous pregnancies", 0, 20, 0)
        prev_aff = c4.number_input("Previous affected children", 0, 20, 0)
        pathway = "pregnant" if pathway_lbl == "Pregnancy risk assessment" else "planning"
        ga = st.number_input("Gestational age (weeks, if pregnant)", 1.0, 42.0, 12.0, 0.5)

        st.markdown("---")
        col_m, col_f = st.columns(2)
        with col_m:
            st.subheader("Biological Mother")
            m_id = st.text_input("Mother Patient ID", value="PT_M_001")
            m_name = st.text_input("Mother Full Name / Label", value="Mother Record 001")
            m_age = st.number_input("Mother Age", 15, 70, 27)
            m_fam = st.selectbox("Mother Family History", ["Unknown", "Reported family history", "Confirmed carrier", "Confirmed affected", "Tested unaffected"], key="m_fam")
            m_fam_note = st.text_input("Mother Family History Notes", key="m_fam_n")
            m_med = st.text_input("Mother Medical History", key="m_med")
            m_consent = st.checkbox("Mother data-processing consent recorded", value=True, key="m_con")

        with col_f:
            st.subheader("Biological Father")
            f_id = st.text_input("Father Patient ID", value="PT_F_001")
            f_name = st.text_input("Father Full Name / Label", value="Father Record 001")
            f_age = st.number_input("Father Age", 15, 80, 29)
            f_fam = st.selectbox("Father Family History", ["Unknown", "Reported family history", "Confirmed carrier", "Confirmed affected", "Tested unaffected"], key="f_fam")
            f_fam_note = st.text_input("Father Family History Notes", key="f_fam_n")
            f_med = st.text_input("Father Medical History", key="f_med")
            f_consent = st.checkbox("Father data-processing consent recorded", value=True, key="f_con")

        if st.form_submit_button("Save / Update Patient & Couple Case", type="primary"):
            try:
                db.upsert_patient(
                    user, patient_id=m_id, full_name=m_name, age=int(m_age),
                    biological_role="Mother", family_history_status=m_fam,
                    family_history_notes=m_fam_note, medical_history=m_med,
                    consent_recorded=m_consent,
                )
                db.upsert_patient(
                    user, patient_id=f_id, full_name=f_name, age=int(f_age),
                    biological_role="Father", family_history_status=f_fam,
                    family_history_notes=f_fam_note, medical_history=f_med,
                    consent_recorded=f_consent,
                )
                db.create_or_update_case(
                    user, case_id=case_id, mother_patient_id=m_id, father_patient_id=f_id,
                    pathway=pathway, gestational_age_weeks=float(ga) if pathway == "pregnant" else None,
                    previous_pregnancies=int(prev_preg), previous_affected_children=int(prev_aff),
                )
                st.session_state["active_case_id"] = case_id.strip()
                st.success(f"Saved case `{case_id}` linking `{m_id}` and `{f_id}` (audit-logged).")
            except (ValueError, PermissionErrorRole) as exc:
                st.error(str(exc))


def _section_lab_analysis(db: ClinicalDatabase, user: dict[str, Any], case_id: str | None) -> None:
    st.title("3. Laboratory Report Analysis")
    _banner()
    if case_id is None:
        st.info("Register or select a case first.")
        return
    bundle = db.get_case_bundle(user, case_id)
    case = bundle["case"]

    if user["role"] != UserRole.PATIENT_READ_ONLY.value:
        parent_choice = st.radio(
            "Select Parent",
            [f"Mother ({case['mother_patient_id']})", f"Father ({case['father_patient_id']})"],
            horizontal=True,
        )
        pid = case["mother_patient_id"] if parent_choice.startswith("Mother") else case["father_patient_id"]

        csv_file = st.file_uploader("Upload Structured Lab CSV (optional)", type=["csv"])
        prefill: LabReportInput | None = None
        entry_mode = "manual"
        if csv_file is not None:
            try:
                prefill = parse_lab_csv_bytes(csv_file.read())
                entry_mode = "csv_extracted_verified"
                st.success("CSV parsed cleanly. Verify all values below before saving.")
            except ValueError as exc:
                st.error(str(exc))

        with st.form("lab_entry_form"):
            r1 = st.columns(5)
            hba = r1[0].number_input("HbA (%)", 0.0, 100.0, float(prefill.HbA_pct) if prefill and prefill.HbA_pct is not None else 58.0, 0.1)
            hbs = r1[1].number_input("HbS (%)", 0.0, 100.0, float(prefill.HbS_pct) if prefill and prefill.HbS_pct is not None else 38.0, 0.1)
            hbc = r1[2].number_input("HbC (%)", 0.0, 100.0, float(prefill.HbC_pct) if prefill and prefill.HbC_pct is not None else 0.0, 0.1)
            hba2 = r1[3].number_input("HbA2 (%)", 0.0, 20.0, float(prefill.HbA2_pct) if prefill and prefill.HbA2_pct is not None else 2.7, 0.1)
            hbf = r1[4].number_input("HbF (%)", 0.0, 100.0, float(prefill.HbF_pct) if prefill and prefill.HbF_pct is not None else 1.0, 0.1)

            r2 = st.columns(5)
            hb = r2[0].number_input("Total Hb (g/dL)", 1.0, 25.0, float(prefill.Hb_gdl) if prefill and prefill.Hb_gdl is not None else 12.5, 0.1)
            mcv = r2[1].number_input("MCV (fL)", 30.0, 150.0, float(prefill.MCV_fl) if prefill and prefill.MCV_fl is not None else 85.0, 0.5)
            mch = r2[2].number_input("MCH (pg)", 10.0, 50.0, float(prefill.MCH_pg) if prefill and prefill.MCH_pg is not None else 28.5, 0.5)
            retic = r2[3].number_input("Retic (%)", 0.0, 60.0, float(prefill.retic_pct) if prefill and prefill.retic_pct is not None else 1.3, 0.1)
            bili = r2[4].number_input("Bilirubin (mg/dL)", 0.0, 40.0, float(prefill.bilirubin_mgdl) if prefill and prefill.bilirubin_mgdl is not None else 0.7, 0.1)

            r3 = st.columns(2)
            tdate = r3[0].text_input("Test Date", value=prefill.test_date if prefill else "2026-12-01")
            lsrc = r3[1].text_input("Laboratory Source", value=prefill.lab_source if prefill else "Haematology HPLC Lab")

            if st.form_submit_button("Validate & Save Laboratory Record", type="primary"):
                lab = LabReportInput(
                    HbA_pct=hba, HbA2_pct=hba2, HbF_pct=hbf, HbS_pct=hbs, HbC_pct=hbc,
                    Hb_gdl=hb, MCV_fl=mcv, MCH_pg=mch, retic_pct=retic, bilirubin_mgdl=bili,
                    test_date=tdate, lab_source=lsrc,
                    extraction_confidence="CSV parsed & verified" if entry_mode != "manual" else "Manual verified entry",
                )
                errs = validate_lab_values(lab)
                if errs:
                    for e in errs:
                        st.error(e)
                else:
                    interp = interpret_lab_hbb(lab)
                    db.save_lab_record(
                        user, case_id=case_id, patient_id=pid, test_date=tdate, lab_source=lsrc,
                        entry_mode=entry_mode, payload=lab.to_dict(),
                        interpretation={
                            "inferred_diplotype": interp.inferred_diplotype,
                            "status": interp.status.value,
                            "abnormal_flags": list(interp.abnormal_flags),
                            "limitations": list(interp.limitations),
                            "requires_specialist_review": interp.requires_specialist_review,
                        },
                    )
                    st.success(f"Saved laboratory record for `{pid}` (Pattern: {interp.inferred_diplotype or 'Indeterminate'}).")
                    st.rerun()

    st.subheader("Saved Laboratory Records")
    for rec in bundle["lab_records"]:
        interp = json.loads(rec["interpretation_json"])
        with st.expander(f"{rec['patient_id']} | Date: {rec['test_date']} | Source: {rec['lab_source']} | Mode: {rec['entry_mode']}"):
            st.json(json.loads(rec["payload_json"]))
            st.json(interp)


def _section_vcf_analysis(db: ClinicalDatabase, user: dict[str, Any], case_id: str | None) -> None:
    st.title("4. Genetic Variant Analysis (VCF + QC + ACMG)")
    _banner()
    if case_id is None:
        st.info("Register or select a case first.")
        return
    bundle = db.get_case_bundle(user, case_id)
    case = bundle["case"]
    st.caption(
        "Panel limitation: targeted 5-SNP GRCh38 analysis covers rs334 (HbS), rs33930165 (HbC), "
        "and 3 HbF modifiers. Deletions, duplications, structural variants, and beta-thalassaemia mutations are NOT captured."
    )

    if user["role"] != UserRole.PATIENT_READ_ONLY.value:
        parent_choice = st.radio("Target Parent", [case["mother_patient_id"], case["father_patient_id"]], horizontal=True)
        panel_vcfs = sorted(VCF_DIR.glob("*.vcf")) if VCF_DIR.is_dir() else []
        src_choice = st.selectbox("VCF Input Source", ["(Upload .vcf / .vcf.gz)"] + [p.name for p in panel_vcfs])
        raw_bytes: bytes | None = None
        fname = ""
        if src_choice == "(Upload .vcf / .vcf.gz)":
            up = st.file_uploader("Upload VCF", type=["vcf", "gz"])
            if up is not None:
                raw_bytes = up.read()
                fname = up.name
        else:
            raw_bytes = (VCF_DIR / src_choice).read_bytes()
            fname = src_choice

        if st.button("Parse, QC & Save VCF Record", type="primary", disabled=raw_bytes is None):
            assert raw_bytes is not None
            try:
                parsed = parse_vcf_bytes(raw_bytes, source=fname)
                interp = interpret_parsed(parsed)
                qc = parsed.qc_summary()
                db.save_vcf_record(
                    user, case_id=case_id, patient_id=parent_choice, filename=fname,
                    raw_bytes=raw_bytes, genome_build=qc.get("genome_build") or "GRCh38 (assumed)",
                    qc_summary=qc, interpretation=interp.to_dict(),
                    usable_dosages=parsed.dosages(usable_only=True),
                )
                st.success(f"Saved VCF `{fname}` for `{parent_choice}` (HBB usable={qc['hbb_usable']}, Diplotype={interp.diplotype}).")
                st.rerun()
            except VCFError as exc:
                st.error(f"Invalid VCF: {exc}")

    st.subheader("Saved VCF Records")
    for rec in bundle["vcf_records"]:
        with st.expander(f"{rec['patient_id']} | {rec['filename']} | Build: {rec['genome_build']} | SHA-256: {rec['sha256_hash'][:12]}..."):
            st.json(json.loads(rec["qc_summary_json"]))
            st.json(json.loads(rec["interpretation_json"]))


def _section_ml_centre(db: ClinicalDatabase, user: dict[str, Any], case_id: str | None) -> None:
    st.title("5. Model-Based Analysis & Explainability")
    _banner()
    st.info(
        "Strict clinical separation enforced: Model-based predictions provide quantitative decision-support "
        "estimates and feature attributions only. They are never used as laboratory-confirmed genotypes, "
        "Mendelian inheritance probabilities, or prenatal diagnostic findings."
    )

    tab_xgb, tab_cnn = st.tabs(["A. XGBoost Clinical Severity Model", "B. 12-Channel HBB Sequence Model"])

    with tab_xgb:
        st.markdown(f"**Model artifact:** `{DEFAULT_XGB_BUNDLE_PATH}`")
        metrics = load_tabular_metrics()
        if metrics:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Calibrated CV Accuracy", f"{metrics['calibrated_accuracy']:.4f}")
            c2.metric("Guardrail-Audited Acc", f"{metrics['guardrail_audit']['accuracy_after_guardrail']:.4f}")
            c3.metric("Class 3 PR-AUC", f"{metrics['calibrated_pr_auc_per_class']['3']:.4f}")
            c4.metric("Calibrated ECE", f"{metrics['calibrated_ece']:.4f}")
            with st.expander("Cross-Validation Metrics & Calibrated Confusion Matrix"):
                st.json(metrics)

        if case_id is not None and user["role"] != UserRole.PATIENT_READ_ONLY.value:
            bundle = db.get_case_bundle(user, case_id)
            case = bundle["case"]
            pid = st.selectbox("Select Parent for Tabular Severity Inference", [case["mother_patient_id"], case["father_patient_id"]])
            latest_vcf = next((v for v in bundle["vcf_records"] if v["patient_id"] == pid), None)
            latest_lab = next((l for l in bundle["lab_records"] if l["patient_id"] == pid), None)
            if latest_vcf is None or latest_lab is None:
                st.warning("Requires both a saved VCF (all 5 panel SNPs passing QC) and a saved Lab record for this parent.")
            else:
                dosages = json.loads(latest_vcf["usable_dosages_json"])
                lab_p = json.loads(latest_lab["payload_json"])
                labs = {k: lab_p.get(k) for k in ("HbF_pct", "Hb_gdl", "MCV_fl", "retic_pct")}
                if any(v is None for v in labs.values()):
                    st.warning("Latest lab record is missing one of HbF_pct, Hb_gdl, MCV_fl, retic_pct required by XGBoost.")
                elif st.button("Run XGBoost Severity Inference & SHAP", type="primary"):
                    try:
                        shap_png = REPORTS_DIR / f"shap_{case_id}_{pid}.png"
                        out = run_xgboost_severity_inference(dosages, labs, shap_out_path=shap_png)
                        db.save_ml_run(
                            user, case_id=case_id, patient_id=pid,
                            model_type=out["model_type"], model_version=out["model_version"],
                            input_summary={"dosages": dosages, "labs": labs}, output=out,
                        )
                        st.info(out["experimental_notice"])
                        for w in out["ood_warnings"]:
                            st.warning(w)
                        pred = out["prediction"]
                        m1, m2 = st.columns(2)
                        m1.metric("Raw ML Class", pred["ml_class"])
                        m2.metric("Guardrail-Constrained Class", f"{pred['final_class']} ({out['predicted_label']})")
                        if out.get("shap_plot_path"):
                            st.image(out["shap_plot_path"])
                    except (FileNotFoundError, DataValidationError) as exc:
                        st.error(str(exc))

    with tab_cnn:
        st.markdown(f"**Model artifact:** `{DEFAULT_CNN_PATH}`")
        from src.sequence_encoder import hbb_window

        choice = st.radio("101-bp HBB Sequence Window", ["HbA (Normal)", "HbS (c.20A>T)", "HbC (c.19G>A)", "Custom 101-bp"], horizontal=True)
        seq = st.text_input("Alt 101-bp sequence", value=hbb_window({"HbA (Normal)": "A", "HbS (c.20A>T)": "S", "HbC (c.19G>A)": "C"}[choice])) if choice != "Custom 101-bp" else st.text_input("Custom 101-bp DNA sequence", value=hbb_window("A"))
        if st.button("Run 12-Channel CNN Sequence Score", type="primary"):
            try:
                res_cnn = run_hbb_cnn_inference(seq)
                st.info(res_cnn["experimental_notice"])
                c1, c2, c3 = st.columns(3)
                c1.metric("Sequence Model Score", f"{res_cnn['pathogenicity_score']:.4f}")
                c2.metric("Bases Different vs Ref", res_cnn["n_differences_vs_ref"])
                c3.metric("Internal Evaluation ROC-AUC", f"{res_cnn['validation_summary'].get('test_roc_auc', 0):.4f}")
                if case_id is not None and user["role"] != UserRole.PATIENT_READ_ONLY.value:
                    db.save_ml_run(
                        user, case_id=case_id, patient_id="sequence_probe",
                        model_type=res_cnn["model_type"], model_version=res_cnn["model_version"],
                        input_summary={"diffs": res_cnn["differences"]}, output=res_cnn,
                    )
            except (FileNotFoundError, ImportError, ValueError) as exc:
                st.error(str(exc))


def _section_inheritance_counselling(db: ClinicalDatabase, user: dict[str, Any], case_id: str | None) -> None:
    st.title("6. Inheritance Analysis & Counselling")
    _banner()
    if case_id is None:
        st.info("Register or select a case first.")
        return
    bundle = db.get_case_bundle(user, case_id)
    res = _reconstruct_case_assessment(bundle)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Mother: `{res.mother_assessment.parent_id}`")
        st.markdown(f"**Evidence Status:** {_STATUS_BADGE[res.mother_assessment.status]}")
        st.write("Established:", f"Hb{res.mother_assessment.established_diplotype}" if res.mother_assessment.established_diplotype else "Withheld / Unestablished")
    with c2:
        st.subheader(f"Father: `{res.father_assessment.parent_id}`")
        st.markdown(f"**Evidence Status:** {_STATUS_BADGE[res.father_assessment.status]}")
        st.write("Established:", f"Hb{res.father_assessment.established_diplotype}" if res.father_assessment.established_diplotype else "Withheld / Unestablished")

    if not res.calculable or res.offspring_risk is None or res.punnett_square is None:
        st.error(res.status_summary)
        st.warning(res.plain_explanation)
        for rec in res.counselling_recommendations:
            st.markdown(f"- {rec}")
        return

    risk = res.offspring_risk
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sickle Cell Disease (SS+SC)", f"{risk.p_sickle_cell_disease * 100:g}%")
    m2.metric("Carrier (AS+AC)", f"{risk.p_carrier * 100:g}%")
    m3.metric("Unaffected (AA)", f"{risk.p_unaffected * 100:g}%")
    m4.metric("HbC Disease (CC)", f"{risk.p_hbc_disease * 100:g}%")

    m_dip = res.mother_assessment.established_diplotype or "??"
    f_dip = res.father_assessment.established_diplotype or "??"
    st.subheader("2×2 Punnett Square")
    st.table(
        pd.DataFrame(
            {
                f"Father {f_dip[0]}": [f"Hb{res.punnett_square[0][0].offspring_diplotype}", f"Hb{res.punnett_square[1][0].offspring_diplotype}"],
                f"Father {f_dip[1]}": [f"Hb{res.punnett_square[0][1].offspring_diplotype}", f"Hb{res.punnett_square[1][1].offspring_diplotype}"],
            },
            index=[f"Mother {m_dip[0]}", f"Mother {m_dip[1]}"],
        )
    )
    st.write(res.plain_explanation)
    st.info("Important: Parental probabilities apply to each pregnancy independently and do NOT diagnose an unborn child.")
    for rec in res.counselling_recommendations:
        st.markdown(f"- {rec}")


def _section_clinical_review(db: ClinicalDatabase, user: dict[str, Any], case_id: str | None) -> None:
    st.title("7. Clinical Review & Professional Sign-Off")
    _banner()
    if case_id is None:
        st.info("Select a case first.")
        return
    bundle = db.get_case_bundle(user, case_id)
    case = bundle["case"]
    st.write(f"**Current Status:** `{case['review_status']}` | **Signed Off:** `{bool(case['signed_off'])}`")

    if user["role"] not in (UserRole.DOCTOR.value, UserRole.GENETIC_COUNSELLOR.value):
        st.warning("Only a Doctor or Genetic Counsellor may approve, reject, or sign off clinical assessments.")
        return

    with st.form("review_form"):
        status_choice = st.selectbox(
            "Review Decision",
            [s.value for s in ReviewStatus],
            index=[s.value for s in ReviewStatus].index(case["review_status"]),
        )
        clin_notes = st.text_area("Clinical Notes", value=case.get("clinical_notes", ""))
        couns_notes = st.text_area("Counselling Notes", value=case.get("counselling_notes", ""))
        test_notes = st.text_area("Further Testing / Specialist Review Notes", value=case.get("further_testing_notes", ""))
        sign_off = st.checkbox("Digitally sign off final assessment (requires Approved status)", value=bool(case.get("signed_off")))
        if st.form_submit_button("Save Clinical Review", type="primary"):
            try:
                db.review_and_sign_off_case(
                    user,
                    case_id=case_id,
                    review_status=ReviewStatus(status_choice),
                    clinical_notes=clin_notes,
                    counselling_notes=couns_notes,
                    further_testing_notes=test_notes,
                    sign_off=sign_off,
                )
                st.success("Clinical review recorded in database & audit log.")
                st.rerun()
            except (ValueError, PermissionErrorRole) as exc:
                st.error(str(exc))


def _section_reports_and_admin(db: ClinicalDatabase, user: dict[str, Any], case_id: str | None) -> None:
    st.title("8. Clinical Reports & Audit")
    _banner()
    if case_id is not None:
        bundle = db.get_case_bundle(user, case_id)
        res = _reconstruct_case_assessment(bundle)
        m_lab = json.loads(bundle["lab_records"][0]["payload_json"]) if bundle["lab_records"] else None
        pdf = build_couple_pdf_report(
            res,
            case_record=bundle["case"],
            mother_record=bundle["mother"],
            father_record=bundle["father"],
            mother_lab=next((json.loads(r["payload_json"]) for r in bundle["lab_records"] if r["patient_id"] == bundle["case"]["mother_patient_id"]), None),
            father_lab=next((json.loads(r["payload_json"]) for r in bundle["lab_records"] if r["patient_id"] == bundle["case"]["father_patient_id"]), None),
            ml_runs=bundle["ml_runs"],
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.download_button(
                "Download Clinical PDF Report (19 Sections)",
                data=pdf,
                file_name=f"{case_id}_clinical_report.pdf",
                mime="application/pdf",
                type="primary",
            ):
                db.record_report_export(user, case_id=case_id, review_status=bundle["case"]["review_status"], pdf_bytes=pdf)
        with c2:
            st.download_button(
                "Download Case JSON Export",
                data=json.dumps({"case": bundle["case"], "status_summary": res.status_summary, "offspring_risk": res.offspring_risk.to_dict() if res.offspring_risk else None}, indent=2, default=str),
                file_name=f"{case_id}_case_export.json",
                mime="application/json",
            )

    if user["role"] == UserRole.ADMINISTRATOR.value:
        st.markdown("---")
        st.subheader("Administrator: Backup & Audit Log")
        if st.button("Create Database Backup Snapshot"):
            bpath = db.backup_database(user, db.db_path.parent / "backups" / "clinical_cases_backup.db")
            st.success(f"Backup written to `{bpath}`.")
        logs = db.get_audit_logs(user["role"], limit=50)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)


def main() -> None:
    db = _get_db()
    user = _login_gate(db)
    if user is None:
        return

    sections = [
        "1. Clinical Dashboard",
        "2. Patient Case Management",
        "3. Laboratory Report Analysis",
        "4. Genetic Variant Analysis",
        "5. Model-Based Analysis",
        "6. Inheritance Analysis & Counselling",
        "7. Clinical Review & Sign-Off",
        "8. Clinical Reports & Audit",
    ]
    nav = st.sidebar.radio("Clinical Navigation", sections)
    active_case = _select_active_case(db, user)

    if nav == sections[0]:
        _section_dashboard(db, user)
    elif nav == sections[1]:
        _section_patient_couple_mgmt(db, user)
    elif nav == sections[2]:
        _section_lab_analysis(db, user, active_case)
    elif nav == sections[3]:
        _section_vcf_analysis(db, user, active_case)
    elif nav == sections[4]:
        _section_ml_centre(db, user, active_case)
    elif nav == sections[5]:
        _section_inheritance_counselling(db, user, active_case)
    elif nav == sections[6]:
        _section_clinical_review(db, user, active_case)
    elif nav == sections[7]:
        _section_reports_and_admin(db, user, active_case)


if __name__ == "__main__":
    main()
