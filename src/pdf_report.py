"""Complete 19-section clinical-style medical genetics PDF report generator."""

from __future__ import annotations

import io
import json
from datetime import date
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .inheritance_engine import CoupleInheritanceResult, ParentEvidenceAssessment


_NAVY = colors.HexColor("#1B365D")
_TEAL = colors.HexColor("#0E7490")
_SLATE = colors.HexColor("#475569")
_LIGHT_BG = colors.HexColor("#F1F5F9")
_WARN_BG = colors.HexColor("#FEF3C7")
_ALERT_BG = colors.HexColor("#FEE2E2")
_BORDER = colors.HexColor("#CBD5E1")


def _fmt_num(val: float | None, unit: str = "") -> str:
    if val is None:
        return "Not provided"
    return f"{val:g}{(' ' + unit) if unit else ''}"


def _kv_table(rows: list[list[str]], col1: float = 58.0, col2: float = 112.0) -> Table:
    tbl = Table(rows, colWidths=[col1 * mm, col2 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), _LIGHT_BG),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    return tbl


def _parent_flowables(
    assessment: ParentEvidenceAssessment,
    patient_meta: dict[str, Any] | None,
    latest_lab_payload: dict[str, Any] | None,
    styles: Any,
) -> list[Any]:
    elems: list[Any] = []
    name = (patient_meta or {}).get("full_name", assessment.parent_id)
    age = (patient_meta or {}).get("age", "N/A")
    fam = (patient_meta or {}).get("family_history_status", "Unknown")
    fam_notes = (patient_meta or {}).get("family_history_notes", "")
    med_hx = (patient_meta or {}).get("medical_history", "")

    elems.append(Paragraph(f"{assessment.role}: {name} (ID: {assessment.parent_id})", styles["SubHeading"]))
    established = (
        f"Hb{assessment.established_diplotype} ({assessment.diplotype_label})"
        if assessment.established_diplotype
        else "Not established / Withheld"
    )
    rows = [
        ["Age / Biological Role", f"{age} yrs / {assessment.role}"],
        ["Family History", f"{fam}" + (f" — {fam_notes}" if fam_notes else "")],
        ["Medical History", med_hx or "None recorded"],
        ["Established HBB Genotype", established],
        ["Evidence Status", assessment.status.value],
        ["Specialist Review Required", "Yes" if assessment.requires_specialist_review else "No"],
    ]
    elems.append(_kv_table(rows))
    elems.append(Spacer(1, 2.5 * mm))

    if latest_lab_payload:
        lab_summary = (
            f"HbA={_fmt_num(latest_lab_payload.get('HbA_pct'), '%')}, "
            f"HbS={_fmt_num(latest_lab_payload.get('HbS_pct'), '%')}, "
            f"HbC={_fmt_num(latest_lab_payload.get('HbC_pct'), '%')}, "
            f"HbA2={_fmt_num(latest_lab_payload.get('HbA2_pct'), '%')}, "
            f"HbF={_fmt_num(latest_lab_payload.get('HbF_pct'), '%')}, "
            f"Hb={_fmt_num(latest_lab_payload.get('Hb_gdl'), 'g/dL')}, "
            f"MCV={_fmt_num(latest_lab_payload.get('MCV_fl'), 'fL')} "
            f"(Source: {latest_lab_payload.get('lab_source') or 'N/A'}, Date: {latest_lab_payload.get('test_date') or 'N/A'})"
        )
        elems.append(Paragraph(f"<b>Laboratory Results:</b> {lab_summary}", styles["BodySmall"]))

    if assessment.vcf_parsed is not None:
        qc = assessment.vcf_parsed.qc_summary()
        elems.append(
            Paragraph(
                f"<b>VCF Variant Findings:</b> Sample {qc.get('sample_id')}, Build {qc.get('genome_build') or 'GRCh38 (assumed)'}, "
                f"Panel QC {qc.get('n_passed')}/{qc.get('n_panel_loci')} passed, HBB usable={qc.get('hbb_usable')}.",
                styles["BodySmall"],
            )
        )
    elif assessment.vcf_error:
        elems.append(Paragraph(f"<b>VCF Error:</b> {assessment.vcf_error}", styles["BodySmall"]))

    if assessment.lab_interpretation.abnormal_flags:
        elems.append(Paragraph("<b>Abnormal Flags:</b> " + "; ".join(assessment.lab_interpretation.abnormal_flags), styles["BodySmall"]))
    if assessment.supporting_evidence:
        elems.append(Paragraph("<b>Evidence Quality & Support:</b> " + " ".join(assessment.supporting_evidence), styles["BodySmall"]))
    if assessment.limitations:
        elems.append(Paragraph("<b>Limitations:</b> " + " ".join(assessment.limitations), styles["BodySmall"]))
    if assessment.missing_information:
        elems.append(Paragraph("<b>Missing Information:</b> " + "; ".join(assessment.missing_information), styles["BodySmall"]))
    elems.append(Spacer(1, 3 * mm))
    return elems


def build_couple_pdf_report(
    result: CoupleInheritanceResult,
    *,
    case_record: dict[str, Any] | None = None,
    mother_record: dict[str, Any] | None = None,
    father_record: dict[str, Any] | None = None,
    mother_lab: dict[str, Any] | None = None,
    father_lab: dict[str, Any] | None = None,
    ml_runs: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a complete 19-section clinical genetics assessment PDF from live case data."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"Clinical Genetic Assessment - {result.couple_id}",
    )
    base = getSampleStyleSheet()
    styles = {
        "TitleMain": ParagraphStyle("TitleMain", parent=base["Heading1"], fontSize=15, textColor=_NAVY, spaceAfter=3),
        "Subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontSize=9, textColor=_SLATE, spaceAfter=7),
        "SectionHeading": ParagraphStyle("SectionHeading", parent=base["Heading2"], fontSize=11, textColor=_TEAL, spaceBefore=6, spaceAfter=3),
        "SubHeading": ParagraphStyle("SubHeading", parent=base["Heading3"], fontSize=10, textColor=_NAVY, spaceBefore=4, spaceAfter=2),
        "BodySmall": ParagraphStyle("BodySmall", parent=base["Normal"], fontSize=8.5, leading=12, spaceAfter=2.5),
        "Banner": ParagraphStyle("Banner", parent=base["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#7F1D1D")),
    }

    story: list[Any] = []
    # 1-3. Clinic & App Info, Case ID, Assessment Date
    story.append(Paragraph("Sickle Cell Clinical Assessment & Genetic Counselling Report", styles["TitleMain"]))
    pathway_txt = (
        f"Already Pregnant (Gestational age: {_fmt_num(result.gestational_age_weeks, 'weeks')})"
        if result.pathway == "pregnant"
        else "Planning Pregnancy (Preconception)"
    )
    review_status = (case_record or {}).get("review_status", "Draft / Pending Review")
    story.append(
        Paragraph(
            f"<b>System:</b> Sickle Cell Inheritance & Prenatal Risk Assessment System (Supervised Clinical Decision Support) | "
            f"<b>Case ID:</b> {result.couple_id} | <b>Assessment Date:</b> {date.today().isoformat()} | "
            f"<b>Review Status:</b> {review_status}",
            styles["Subtitle"],
        )
    )

    if result.is_synthetic_demo:
        demo_tbl = Table(
            [[Paragraph("<b>SYNTHETIC DEMONSTRATION RECORD:</b> Generated for educational/validation use only. Not a real patient.", styles["Banner"])]],
            colWidths=[176 * mm],
        )
        demo_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), _WARN_BG), ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#D97706")), ("PADDING", (0, 0), (-1, -1), 5)]))
        story.append(demo_tbl)
        story.append(Spacer(1, 3 * mm))

    # 4-6. Patient & Partner Details, Pregnancy Status, Family History
    story.append(Paragraph("1. Case Overview & Pregnancy Context", styles["SectionHeading"]))
    story.append(
        _kv_table(
            [
                ["Pathway / Pregnancy Status", pathway_txt],
                ["Previous Pregnancies", str(result.previous_pregnancies)],
                ["Previous Affected Children", str(result.previous_affected_children)],
                ["Inheritance Calculation Status", result.status_summary],
                ["Specialist Review Flag", "YES — Review Required" if result.requires_specialist_review else "No"],
            ]
        )
    )
    story.append(Spacer(1, 3 * mm))

    # 7-9, 11. Parental Findings, Lab, VCF, Evidence Quality, Parental Genotypes
    story.append(Paragraph("2. Parental Profiles, Laboratory & Genetic Variant Findings", styles["SectionHeading"]))
    story.extend(_parent_flowables(result.mother_assessment, mother_record, mother_lab, styles))
    story.extend(_parent_flowables(result.father_assessment, father_record, father_lab, styles))

    # 10. Separate Model-Based Findings Section
    story.append(Paragraph("3. Model-Based Analysis Findings (Decision Support)", styles["SectionHeading"]))
    if ml_runs:
        for run in ml_runs[:4]:
            out = json.loads(run["output_json"]) if isinstance(run.get("output_json"), str) else run.get("output_json", {})
            mtype = run.get("model_type", "ml_model")
            if mtype == "tabular_severity_classifier":
                pred = out.get("prediction", {})
                story.append(
                    Paragraph(
                        f"• <b>XGBoost Severity Estimate</b> (Patient {run.get('patient_id')}, {run.get('model_version')}): "
                        f"Raw class={pred.get('ml_class')}, Guardrail class={pred.get('final_class')} ({out.get('predicted_label')}). "
                        f"<i>{out.get('experimental_notice', '')}</i>",
                        styles["BodySmall"],
                    )
                )
            elif mtype == "hbb_sequence_cnn":
                story.append(
                    Paragraph(
                        f"• <b>12-Channel HBB Sequence CNN</b> (Patient {run.get('patient_id')}, {run.get('model_version')}): "
                        f"Score={out.get('pathogenicity_score')}, diffs_vs_ref={out.get('n_differences_vs_ref')}. "
                        f"<i>{out.get('experimental_notice', '')}</i>",
                        styles["BodySmall"],
                    )
                )
    else:
        story.append(Paragraph("No experimental ML inference runs were recorded for this case.", styles["BodySmall"]))

    # 12-13. Punnett Square & Offspring Genotype Probabilities
    story.append(Paragraph("4. Mendelian Inheritance, Punnett Square & Offspring Probabilities", styles["SectionHeading"]))
    if result.calculable and result.punnett_square is not None and result.offspring_risk is not None:
        m_dip = result.mother_assessment.established_diplotype or "??"
        f_dip = result.father_assessment.established_diplotype or "??"
        p_rows = [
            ["Mother \\ Father", f"Father {f_dip[0]}", f"Father {f_dip[1]}"],
            [
                f"Mother {m_dip[0]}",
                f"Hb{result.punnett_square[0][0].offspring_diplotype} ({result.punnett_square[0][0].category.replace('_', ' ')})",
                f"Hb{result.punnett_square[0][1].offspring_diplotype} ({result.punnett_square[0][1].category.replace('_', ' ')})",
            ],
            [
                f"Mother {m_dip[1]}",
                f"Hb{result.punnett_square[1][0].offspring_diplotype} ({result.punnett_square[1][0].category.replace('_', ' ')})",
                f"Hb{result.punnett_square[1][1].offspring_diplotype} ({result.punnett_square[1][1].category.replace('_', ' ')})",
            ],
        ]
        p_tbl = Table(p_rows, colWidths=[44 * mm, 66 * mm, 66 * mm])
        p_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BACKGROUND", (0, 1), (0, -1), _LIGHT_BG),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.75, _BORDER),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(p_tbl)
        story.append(Spacer(1, 3 * mm))

        risk = result.offspring_risk
        prob_rows = [["Offspring Genotype", "Probability (%)", "Exact Fraction", "Clinical Category"]]
        for dip, prob in risk.hbb_distribution.items():
            if prob > 0:
                prob_rows.append([f"Hb{dip}", f"{prob * 100:g}%", risk.hbb_distribution_fractions[dip], "Disease" if dip in ("SS", "SC", "CC") else ("Carrier" if dip in ("AS", "AC") else "Unaffected")])
        prob_rows.append(["Total Sickle Cell Disease (SS+SC)", f"{risk.p_sickle_cell_disease * 100:g}%", "-", "Disease-associated"])
        prob_rows.append(["Total Carrier (AS+AC)", f"{risk.p_carrier * 100:g}%", "-", "Carrier"])
        prob_tbl = Table(prob_rows, colWidths=[52 * mm, 32 * mm, 30 * mm, 62 * mm])
        prob_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _TEAL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BACKGROUND", (0, -2), (-1, -1), _LIGHT_BG),
                    ("FONTNAME", (0, -2), (-1, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                    ("PADDING", (0, 0), (-1, -1), 4.5),
                ]
            )
        )
        story.append(prob_tbl)
        story.append(Spacer(1, 2.5 * mm))
        story.append(Paragraph(result.plain_explanation, styles["BodySmall"]))
    else:
        warn_tbl = Table(
            [[Paragraph(f"<b>Calculation Withheld:</b> {result.plain_explanation}", styles["Banner"])]],
            colWidths=[176 * mm],
        )
        warn_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), _ALERT_BG), ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#DC2626")), ("PADDING", (0, 0), (-1, -1), 5)]))
        story.append(warn_tbl)

    # 14-16. Limitations, Counselling & Further Testing Considerations
    story.append(Paragraph("5. Counselling, Further Testing & Limitations", styles["SectionHeading"]))
    for rec in result.counselling_recommendations:
        story.append(Paragraph(f"• {rec}", styles["BodySmall"]))
    for lim in result.limitations:
        story.append(Paragraph(f"• <i>Limitation:</i> {lim}", styles["BodySmall"]))

    # 17-18. Reviewer Notes & Professional Sign-Off
    story.append(Paragraph("6. Professional Clinical Review & Sign-Off", styles["SectionHeading"]))
    cr = case_record or {}
    story.append(
        _kv_table(
            [
                ["Review Status", cr.get("review_status", "Draft / Pending Review")],
                ["Reviewer", f"{cr.get('reviewer_username') or 'Pending'} ({cr.get('reviewer_role') or '-'})"],
                ["Review Date", cr.get("review_date") or "Pending"],
                ["Clinical Notes", cr.get("clinical_notes") or "None recorded"],
                ["Counselling Notes", cr.get("counselling_notes") or "None recorded"],
                ["Further Testing Notes", cr.get("further_testing_notes") or "None recorded"],
                ["Professional Sign-Off", f"SIGNED OFF at {cr.get('signed_off_at')}" if cr.get("signed_off") else "NOT SIGNED OFF (Draft / Unapproved)"],
            ]
        )
    )
    story.append(Spacer(1, 3 * mm))

    # 19. Medical Disclaimer
    story.append(Paragraph("7. Medical & Regulatory Disclaimer", styles["SectionHeading"]))
    story.append(Paragraph(result.disclaimer, styles["BodySmall"]))

    doc.build(story)
    return buf.getvalue()
