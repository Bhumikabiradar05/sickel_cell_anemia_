"""Unit and workflow tests for couple inheritance, lab evidence, PDF report, and UI."""

from __future__ import annotations

import pytest

from src.config import VCF_DIR
from src.inheritance_engine import (
    EvidenceStatus,
    CoupleInput,
    LabReportInput,
    ParentInput,
    assess_couple_inheritance,
    build_punnett_square,
    interpret_lab_hbb,
    parse_lab_csv_bytes,
    synthetic_demo_couple,
)
from src.pdf_report import build_couple_pdf_report


def _lab_for(diplotype: str) -> LabReportInput:
    presets = {
        "AA": LabReportInput(HbA_pct=96.5, HbA2_pct=2.6, HbF_pct=0.9, HbS_pct=0.0, HbC_pct=0.0, Hb_gdl=13.5, MCV_fl=86.0),
        "AS": LabReportInput(HbA_pct=58.0, HbA2_pct=2.7, HbF_pct=1.0, HbS_pct=38.3, HbC_pct=0.0, Hb_gdl=12.8, MCV_fl=84.0),
        "AC": LabReportInput(HbA_pct=59.0, HbA2_pct=2.6, HbF_pct=0.8, HbS_pct=0.0, HbC_pct=37.6, Hb_gdl=12.5, MCV_fl=82.0),
        "SS": LabReportInput(HbA_pct=0.0, HbA2_pct=2.8, HbF_pct=8.5, HbS_pct=88.7, HbC_pct=0.0, Hb_gdl=8.2, MCV_fl=88.0),
        "SC": LabReportInput(HbA_pct=0.0, HbA2_pct=2.5, HbF_pct=3.5, HbS_pct=48.0, HbC_pct=46.0, Hb_gdl=10.8, MCV_fl=80.0),
        "CC": LabReportInput(HbA_pct=0.0, HbA2_pct=2.6, HbF_pct=1.4, HbS_pct=0.0, HbC_pct=96.0, Hb_gdl=11.0, MCV_fl=74.0),
    }
    return presets[diplotype]


@pytest.mark.parametrize(
    ("m_dip", "f_dip", "expected"),
    [
        ("AA", "AA", {"AA": 1.0, "AS": 0.0, "AC": 0.0, "SS": 0.0, "SC": 0.0, "CC": 0.0}),
        ("AA", "AS", {"AA": 0.5, "AS": 0.5, "AC": 0.0, "SS": 0.0, "SC": 0.0, "CC": 0.0}),
        ("AS", "AS", {"AA": 0.25, "AS": 0.5, "AC": 0.0, "SS": 0.25, "SC": 0.0, "CC": 0.0}),
        ("AS", "SS", {"AA": 0.0, "AS": 0.5, "AC": 0.0, "SS": 0.5, "SC": 0.0, "CC": 0.0}),
        ("AS", "AC", {"AA": 0.25, "AS": 0.25, "AC": 0.25, "SS": 0.0, "SC": 0.25, "CC": 0.0}),
        ("SS", "SS", {"AA": 0.0, "AS": 0.0, "AC": 0.0, "SS": 1.0, "SC": 0.0, "CC": 0.0}),
        ("SC", "AS", {"AA": 0.0, "AS": 0.25, "AC": 0.25, "SS": 0.25, "SC": 0.25, "CC": 0.0}),
        ("CC", "AS", {"AA": 0.0, "AS": 0.0, "AC": 0.5, "SS": 0.0, "SC": 0.5, "CC": 0.0}),
    ],
)
def test_supported_parental_combinations_and_punnett_square(
    m_dip: str, f_dip: str, expected: dict[str, float]
) -> None:
    couple = CoupleInput(
        couple_id=f"TEST_{m_dip}_{f_dip}",
        pathway="planning",
        mother=ParentInput(role="Mother", parent_id="M1", lab=_lab_for(m_dip)),
        father=ParentInput(role="Father", parent_id="F1", lab=_lab_for(f_dip)),
    )
    res = assess_couple_inheritance(couple)
    assert res.calculable is True
    assert res.offspring_risk is not None
    assert res.punnett_square is not None

    dist = res.offspring_risk.hbb_distribution
    assert sum(dist.values()) == pytest.approx(1.0, abs=1e-9)
    for k, v in expected.items():
        assert dist[k] == pytest.approx(v, abs=1e-9)

    punnett = build_punnett_square(m_dip, f_dip)
    cells = [punnett[r][c].offspring_diplotype for r in (0, 1) for c in (0, 1)]
    for k, v in expected.items():
        assert cells.count(k) / 4.0 == pytest.approx(v, abs=1e-9)


def test_unknown_parental_genotype_withheld() -> None:
    couple = CoupleInput(
        couple_id="TEST_INCOMPLETE",
        pathway="pregnant",
        gestational_age_weeks=14.0,
        mother=ParentInput(role="Mother", parent_id="M_AS", lab=_lab_for("AS")),
        father=ParentInput(role="Father", parent_id="F_UNK", lab=None, vcf_bytes=None),
    )
    res = assess_couple_inheritance(couple)
    assert res.calculable is False
    assert res.requires_specialist_review is True
    assert res.offspring_risk is None
    assert res.punnett_square is None
    assert res.father_assessment.status == EvidenceStatus.INCOMPLETE


def test_conflicting_hplc_and_vcf_flagged_for_specialist_review() -> None:
    # parent_mother_HbAS.vcf is HbAS, while lab says HbAA -> conflict!
    mom_vcf = (VCF_DIR / "parent_mother_HbAS.vcf").read_bytes()
    dad_vcf = (VCF_DIR / "parent_father_HbAS.vcf").read_bytes()

    couple = CoupleInput(
        couple_id="TEST_CONFLICT",
        pathway="planning",
        mother=ParentInput(
            role="Mother",
            parent_id="M_CONFLICT",
            lab=_lab_for("AA"),
            vcf_bytes=mom_vcf,
            vcf_filename="parent_mother_HbAS.vcf",
        ),
        father=ParentInput(
            role="Father",
            parent_id="F_AS",
            lab=_lab_for("AS"),
            vcf_bytes=dad_vcf,
            vcf_filename="parent_father_HbAS.vcf",
        ),
    )
    res = assess_couple_inheritance(couple)
    assert res.mother_assessment.conflict_detected is True
    assert res.mother_assessment.status == EvidenceStatus.CONFLICTING
    assert res.mother_assessment.established_diplotype is None
    assert res.calculable is False
    assert res.requires_specialist_review is True


def test_invalid_vcf_and_missing_lab_never_invents_genotype() -> None:
    couple = CoupleInput(
        couple_id="TEST_BAD_VCF",
        pathway="planning",
        mother=ParentInput(role="Mother", parent_id="M_BAD", vcf_bytes=b"NOT A VCF FILE", vcf_filename="bad.vcf"),
        father=ParentInput(role="Father", parent_id="F_EMPTY_LAB", lab=LabReportInput(Hb_gdl=11.0)),
    )
    res = assess_couple_inheritance(couple)
    assert res.mother_assessment.vcf_error is not None
    assert res.mother_assessment.established_diplotype is None
    assert res.father_assessment.established_diplotype is None
    assert res.calculable is False


def test_elevated_hba2_flags_possible_beta_thalassaemia_for_review() -> None:
    lab = LabReportInput(HbA_pct=93.0, HbA2_pct=5.2, HbF_pct=1.8, HbS_pct=0.0, HbC_pct=0.0, Hb_gdl=11.2, MCV_fl=68.0)
    interp = interpret_lab_hbb(lab)
    assert interp.inferred_diplotype is None
    assert interp.status == EvidenceStatus.REQUIRES_SPECIALIST_REVIEW
    assert interp.requires_specialist_review is True


def test_parse_lab_csv_bytes_wide_and_key_value() -> None:
    wide_csv = b"HbA_pct,HbS_pct,HbC_pct,HbA2_pct,HbF_pct,Hb_gdl,MCV_fl\n58.0,38.0,0.0,2.8,1.2,12.5,84.0\n"
    lab = parse_lab_csv_bytes(wide_csv)
    assert lab.HbA_pct == pytest.approx(58.0)
    assert lab.HbS_pct == pytest.approx(38.0)
    assert lab.MCV_fl == pytest.approx(84.0)

    kv_csv = b"parameter,value\nHbA,59.0\nHbC,37.5\nHbA2,2.6\n"
    lab2 = parse_lab_csv_bytes(kv_csv)
    assert lab2.HbA_pct == pytest.approx(59.0)
    assert lab2.HbC_pct == pytest.approx(37.5)


def test_synthetic_demo_couple_and_pdf_report_generation() -> None:
    demo = synthetic_demo_couple()
    res = assess_couple_inheritance(demo)
    assert res.is_synthetic_demo is True
    assert res.calculable is True
    assert res.offspring_risk is not None
    assert res.offspring_risk.hbb_distribution["AA"] == pytest.approx(0.25)
    assert res.offspring_risk.hbb_distribution["AS"] == pytest.approx(0.50)
    assert res.offspring_risk.hbb_distribution["SS"] == pytest.approx(0.25)

    pdf = build_couple_pdf_report(res)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1500


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("src/app.py")
    at.run(timeout=30)
    assert len(at.exception) == 0
