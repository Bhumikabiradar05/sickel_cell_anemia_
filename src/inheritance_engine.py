"""Couple-based sickle cell inheritance and parental evidence engine.

Reuses the deterministic Mendelian and ACMG/VCF primitives in
:mod:`src.vcf_parser` (:func:`compute_offspring_risk`,
:func:`offspring_hbb_distribution`, :func:`hbb_diplotype`, :func:`parse_vcf_bytes`,
:func:`interpret_parsed`) and integrates parental HPLC/electrophoresis
laboratory evidence, conflict detection, dynamic 2x2 Punnett squares, and
explicit clinical safeguards.

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.** Inheritance probabilities
   describe each pregnancy under stated Mendelian assumptions and do **not**
   establish an unborn child's actual genotype.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from .config import DISCLAIMER, HBB_RSIDS, MODIFIER_RSIDS
from .vcf_parser import (
    DIPLOTYPE_INFO,
    ClinicalInterpretation,
    GenotypeConsistencyError,
    OffspringRisk,
    ParsedVCF,
    VCFError,
    compute_offspring_risk,
    hbb_diplotype,
    interpret_parsed,
    offspring_hbb_distribution,
    parse_vcf_bytes,
)


class EvidenceStatus(str, Enum):
    """Explicit clinical evidence statuses used across the application."""

    CONFIRMED_GENETIC = "Confirmed by genetic testing"
    CONFIRMED_LAB = "Confirmed by laboratory testing"
    PROVISIONAL = "Provisionally interpreted"
    REPORTED_FAMILY_HISTORY = "Reported family history"
    INCOMPLETE = "Incomplete evidence"
    CONFLICTING = "Conflicting evidence"
    REQUIRES_SPECIALIST_REVIEW = "Requires specialist review"


@dataclass(frozen=True)
class LabReportInput:
    """Parental haematology and HPLC/electrophoresis measurements."""

    HbA_pct: float | None = None
    HbA2_pct: float | None = None
    HbF_pct: float | None = None
    HbS_pct: float | None = None
    HbC_pct: float | None = None
    Hb_gdl: float | None = None
    MCV_fl: float | None = None
    MCH_pg: float | None = None
    retic_pct: float | None = None
    bilirubin_mgdl: float | None = None
    test_date: str = ""
    lab_source: str = ""
    reported_interpretation: str = ""
    extraction_confidence: str = "Manual / verified entry"

    def has_any_hplc_fraction(self) -> bool:
        return any(
            v is not None
            for v in (self.HbA_pct, self.HbS_pct, self.HbC_pct, self.HbA2_pct, self.HbF_pct)
        )

    def missing_key_parameters(self) -> list[str]:
        fields = [
            ("HbA_pct", self.HbA_pct),
            ("HbA2_pct", self.HbA2_pct),
            ("HbF_pct", self.HbF_pct),
            ("HbS_pct", self.HbS_pct),
            ("HbC_pct", self.HbC_pct),
            ("Hb_gdl", self.Hb_gdl),
            ("MCV_fl", self.MCV_fl),
            ("MCH_pg", self.MCH_pg),
            ("retic_pct", self.retic_pct),
            ("bilirubin_mgdl", self.bilirubin_mgdl),
        ]
        return [name for name, val in fields if val is None]

    def abnormal_flags(self) -> list[str]:
        flags: list[str] = []
        if self.HbS_pct is not None and self.HbS_pct >= 1.0:
            flags.append(f"Elevated HbS ({self.HbS_pct:.1f}%)")
        if self.HbC_pct is not None and self.HbC_pct >= 1.0:
            flags.append(f"Elevated HbC ({self.HbC_pct:.1f}%)")
        if self.HbA2_pct is not None and self.HbA2_pct > 3.5:
            flags.append(f"Elevated HbA2 ({self.HbA2_pct:.1f}% > 3.5%; evaluate for beta-thalassaemia trait)")
        if self.HbF_pct is not None and self.HbF_pct > 2.0:
            flags.append(f"Elevated HbF ({self.HbF_pct:.1f}% > 2.0%)")
        if self.Hb_gdl is not None and self.Hb_gdl < 11.5:
            flags.append(f"Low haemoglobin ({self.Hb_gdl:.1f} g/dL)")
        if self.MCV_fl is not None and self.MCV_fl < 80.0:
            flags.append(f"Microcytosis (MCV {self.MCV_fl:.1f} fL < 80 fL)")
        if self.MCH_pg is not None and self.MCH_pg < 27.0:
            flags.append(f"Low MCH ({self.MCH_pg:.1f} pg < 27 pg)")
        if self.retic_pct is not None and self.retic_pct > 2.5:
            flags.append(f"Elevated reticulocytes ({self.retic_pct:.1f}% > 2.5%)")
        if self.bilirubin_mgdl is not None and self.bilirubin_mgdl > 1.2:
            flags.append(f"Elevated bilirubin ({self.bilirubin_mgdl:.1f} mg/dL > 1.2)")
        return flags

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


_CSV_ALIASES: dict[str, str] = {
    "hba": "HbA_pct",
    "hba_pct": "HbA_pct",
    "hba2": "HbA2_pct",
    "hba2_pct": "HbA2_pct",
    "hbf": "HbF_pct",
    "hbf_pct": "HbF_pct",
    "hbs": "HbS_pct",
    "hbs_pct": "HbS_pct",
    "hbc": "HbC_pct",
    "hbc_pct": "HbC_pct",
    "hb": "Hb_gdl",
    "hb_gdl": "Hb_gdl",
    "haemoglobin": "Hb_gdl",
    "hemoglobin": "Hb_gdl",
    "mcv": "MCV_fl",
    "mcv_fl": "MCV_fl",
    "mch": "MCH_pg",
    "mch_pg": "MCH_pg",
    "retic": "retic_pct",
    "retic_pct": "retic_pct",
    "reticulocytes": "retic_pct",
    "bilirubin": "bilirubin_mgdl",
    "bilirubin_mgdl": "bilirubin_mgdl",
    "test_date": "test_date",
    "date": "test_date",
    "lab_source": "lab_source",
    "source": "lab_source",
    "reported_interpretation": "reported_interpretation",
}


def _to_float_or_none(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip().rstrip("%")
    if not s or s.lower() in ("na", "n/a", "null", "none", "."):
        return None
    return float(s)


def validate_lab_values(lab: LabReportInput) -> list[str]:
    """Return human-readable range validation errors for numeric lab inputs."""
    errors: list[str] = []
    pct_fields = (
        ("HbA_pct", lab.HbA_pct),
        ("HbA2_pct", lab.HbA2_pct),
        ("HbF_pct", lab.HbF_pct),
        ("HbS_pct", lab.HbS_pct),
        ("HbC_pct", lab.HbC_pct),
        ("retic_pct", lab.retic_pct),
    )
    for name, val in pct_fields:
        if val is not None and not (0.0 <= val <= 100.0):
            errors.append(f"{name} must be between 0 and 100% (got {val}).")
    if lab.Hb_gdl is not None and not (1.0 <= lab.Hb_gdl <= 25.0):
        errors.append(f"Hb_gdl must be between 1.0 and 25.0 g/dL (got {lab.Hb_gdl}).")
    if lab.MCV_fl is not None and not (30.0 <= lab.MCV_fl <= 150.0):
        errors.append(f"MCV_fl must be between 30.0 and 150.0 fL (got {lab.MCV_fl}).")
    if lab.MCH_pg is not None and not (10.0 <= lab.MCH_pg <= 50.0):
        errors.append(f"MCH_pg must be between 10.0 and 50.0 pg (got {lab.MCH_pg}).")
    if lab.bilirubin_mgdl is not None and not (0.0 <= lab.bilirubin_mgdl <= 40.0):
        errors.append(f"bilirubin_mgdl must be between 0.0 and 40.0 mg/dL (got {lab.bilirubin_mgdl}).")
    fracs = [v for v in (lab.HbA_pct, lab.HbA2_pct, lab.HbF_pct, lab.HbS_pct, lab.HbC_pct) if v is not None]
    if fracs and sum(fracs) > 105.0:
        errors.append(f"Sum of haemoglobin fractions ({sum(fracs):.1f}%) exceeds 105%.")
    return errors


def parse_lab_csv_bytes(data: bytes) -> LabReportInput:
    """Parse a CSV lab report in either wide (header+1 row) or key,value format.

    Raises:
        ValueError: If the CSV cannot be decoded or contains no recognised fields.
    """
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Lab CSV must be UTF-8 text: {exc}") from exc

    rows = [r for r in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in r)]
    if not rows:
        raise ValueError("Uploaded lab CSV is empty.")

    parsed: dict[str, Any] = {}
    if len(rows) >= 2 and len(rows[0]) >= 3:
        headers = [h.strip().lower().replace(" ", "_") for h in rows[0]]
        values = rows[1]
        for h, v in zip(headers, values):
            field_name = _CSV_ALIASES.get(h)
            if field_name:
                parsed[field_name] = v
    else:
        for row in rows:
            if len(row) < 2:
                continue
            key = row[0].strip().lower().replace(" ", "_")
            if key in ("parameter", "analyte", "test", "field"):
                continue
            field_name = _CSV_ALIASES.get(key)
            if field_name:
                parsed[field_name] = row[1]

    if not parsed:
        raise ValueError(
            "No recognised haemoglobin/haematology columns found in CSV "
            "(expected e.g. HbA_pct, HbA2_pct, HbF_pct, HbS_pct, HbC_pct, Hb_gdl, MCV_fl)."
        )

    numeric_fields = {
        "HbA_pct", "HbA2_pct", "HbF_pct", "HbS_pct", "HbC_pct",
        "Hb_gdl", "MCV_fl", "MCH_pg", "retic_pct", "bilirubin_mgdl",
    }
    kwargs: dict[str, Any] = {"extraction_confidence": "CSV parsed (requires user verification)"}
    for k, v in parsed.items():
        if k in numeric_fields:
            kwargs[k] = _to_float_or_none(str(v))
        else:
            kwargs[k] = str(v).strip()
    return LabReportInput(**kwargs)


@dataclass(frozen=True)
class LabInterpretation:
    """Interpretation of parental HPLC/electrophoresis laboratory data."""

    inferred_diplotype: str | None
    status: EvidenceStatus
    evidence_notes: tuple[str, ...]
    limitations: tuple[str, ...]
    abnormal_flags: tuple[str, ...]
    missing_parameters: tuple[str, ...]
    requires_specialist_review: bool


def interpret_lab_hbb(lab: LabReportInput | None) -> LabInterpretation:
    """Infer an HBB diplotype from HPLC/electrophoresis only when unambiguous."""
    if lab is None or not lab.has_any_hplc_fraction():
        return LabInterpretation(
            inferred_diplotype=None,
            status=EvidenceStatus.INCOMPLETE,
            evidence_notes=(),
            limitations=("No HPLC/haemoglobin electrophoresis fractions supplied.",),
            abnormal_flags=tuple(lab.abnormal_flags()) if lab else (),
            missing_parameters=tuple(lab.missing_key_parameters()) if lab else (
                "HbA_pct", "HbA2_pct", "HbF_pct", "HbS_pct", "HbC_pct",
            ),
            requires_specialist_review=True,
        )

    hba = lab.HbA_pct
    hbs = lab.HbS_pct if lab.HbS_pct is not None else 0.0
    hbc = lab.HbC_pct if lab.HbC_pct is not None else 0.0
    hba2 = lab.HbA2_pct
    mcv = lab.MCV_fl
    abnormals = tuple(lab.abnormal_flags())
    missing = tuple(lab.missing_key_parameters())
    notes: list[str] = []
    limits: list[str] = []

    if hba is None and lab.HbS_pct is None and lab.HbC_pct is None:
        return LabInterpretation(
            inferred_diplotype=None,
            status=EvidenceStatus.INCOMPLETE,
            evidence_notes=(),
            limitations=("HbA, HbS, and HbC percentages are all missing; cannot establish HBB pattern.",),
            abnormal_flags=abnormals,
            missing_parameters=missing,
            requires_specialist_review=True,
        )

    beta_thal_suspect = (hba2 is not None and hba2 > 3.5) and (mcv is None or mcv < 80.0)

    # Check clear homozygous/compound patterns (HbA absent or < 5%)
    if (hba is not None and hba < 5.0) and hbs >= 30.0 and hbc >= 30.0:
        notes.append(f"HPLC shows co-dominant HbS ({hbs:.1f}%) and HbC ({hbc:.1f}%) with absent HbA ({hba:.1f}%).")
        return LabInterpretation("SC", EvidenceStatus.CONFIRMED_LAB, tuple(notes), tuple(limits), abnormals, missing, False)

    if (hba is not None and hba < 5.0) and hbs >= 60.0 and hbc < 5.0:
        if beta_thal_suspect:
            limits.append(
                f"HbA2 ({hba2:.1f}%) is elevated with absent HbA; HbS/beta0-thalassaemia cannot be excluded by HPLC alone."
            )
            return LabInterpretation(None, EvidenceStatus.REQUIRES_SPECIALIST_REVIEW, tuple(notes), tuple(limits), abnormals, missing, True)
        notes.append(f"HPLC shows predominant HbS ({hbs:.1f}%) with absent HbA ({hba:.1f}%), consistent with HbSS.")
        return LabInterpretation("SS", EvidenceStatus.CONFIRMED_LAB, tuple(notes), tuple(limits), abnormals, missing, False)

    if (hba is not None and hba < 5.0) and hbc >= 60.0 and hbs < 5.0:
        notes.append(f"HPLC shows predominant HbC ({hbc:.1f}%) with absent HbA ({hba:.1f}%), consistent with HbCC.")
        return LabInterpretation("CC", EvidenceStatus.CONFIRMED_LAB, tuple(notes), tuple(limits), abnormals, missing, False)

    # Carrier patterns (HbA present >= 40%)
    if hba is not None and hba >= 40.0 and hbs >= 20.0 and hbc < 5.0:
        if hbs > hba and beta_thal_suspect:
            limits.append(
                f"HbS ({hbs:.1f}%) exceeds HbA ({hba:.1f}%) with elevated HbA2 ({hba2:.1f}%); "
                "possible HbS/beta+-thalassaemia requires specialist review and molecular confirmation."
            )
            return LabInterpretation(None, EvidenceStatus.REQUIRES_SPECIALIST_REVIEW, tuple(notes), tuple(limits), abnormals, missing, True)
        notes.append(f"HPLC shows HbA ({hba:.1f}%) > HbS ({hbs:.1f}%), consistent with HbAS trait.")
        return LabInterpretation("AS", EvidenceStatus.CONFIRMED_LAB, tuple(notes), tuple(limits), abnormals, missing, False)

    if hba is not None and hba >= 40.0 and hbc >= 20.0 and hbs < 5.0:
        notes.append(f"HPLC shows HbA ({hba:.1f}%) and HbC ({hbc:.1f}%), consistent with HbAC trait.")
        return LabInterpretation("AC", EvidenceStatus.CONFIRMED_LAB, tuple(notes), tuple(limits), abnormals, missing, False)

    # Normal HbAA
    if hba is not None and hba >= 90.0 and hbs < 1.0 and hbc < 1.0:
        if beta_thal_suspect:
            limits.append(
                f"HbA2 is elevated ({hba2:.1f}% > 3.5%); beta-thalassaemia trait is possible and is not captured as simple HbAA."
            )
            return LabInterpretation(None, EvidenceStatus.REQUIRES_SPECIALIST_REVIEW, tuple(notes), tuple(limits), abnormals, missing, True)
        notes.append(f"HPLC shows normal adult HbA ({hba:.1f}%) without HbS/HbC.")
        return LabInterpretation("AA", EvidenceStatus.CONFIRMED_LAB, tuple(notes), tuple(limits), abnormals, missing, False)

    limits.append(
        "HPLC/electrophoresis fractions do not match an unambiguous HbAA/AS/AC/SS/SC/CC pattern "
        "(e.g. recent transfusion, missing fraction, or possible thalassaemia interaction)."
    )
    return LabInterpretation(None, EvidenceStatus.INCOMPLETE, tuple(notes), tuple(limits), abnormals, missing, True)


@dataclass(frozen=True)
class ParentInput:
    """All supplied information for one biological parent."""

    role: str  # "Mother" or "Father"
    parent_id: str = ""
    age: int | None = None
    family_history_status: str = "Unknown"  # Confirmed affected / Confirmed carrier / Tested unaffected / Reported family history / Unknown
    family_history_notes: str = ""
    lab: LabReportInput | None = None
    vcf_bytes: bytes | None = None
    vcf_filename: str = ""


@dataclass(frozen=True)
class ParentEvidenceAssessment:
    """Reconciled genetic + laboratory evidence for one parent."""

    role: str
    parent_id: str
    established_diplotype: str | None
    diplotype_label: str | None
    status: EvidenceStatus
    lab_interpretation: LabInterpretation
    vcf_parsed: ParsedVCF | None
    vcf_interpretation: ClinicalInterpretation | None
    vcf_error: str | None
    supporting_evidence: tuple[str, ...]
    limitations: tuple[str, ...]
    missing_information: tuple[str, ...]
    conflict_detected: bool
    requires_specialist_review: bool
    usable_dosages: dict[str, int | None] | None


def _diplotype_to_hbb_dosages(diplotype: str) -> dict[str, int | None]:
    """Convert canonical diplotype (AA..CC) into HBB panel dosages."""
    if diplotype not in DIPLOTYPE_INFO:
        raise ValueError(f"Unsupported diplotype: {diplotype!r}")
    out: dict[str, int | None] = {
        "rs334": diplotype.count("S"),
        "rs33930165": diplotype.count("C"),
    }
    for rsid in MODIFIER_RSIDS:
        out[rsid] = None
    return out


def assess_parent_evidence(parent: ParentInput) -> ParentEvidenceAssessment:
    """Combine VCF and laboratory evidence for one parent without inventing missing genotypes."""
    lab_interp = interpret_lab_hbb(parent.lab)

    vcf_parsed: ParsedVCF | None = None
    vcf_interp: ClinicalInterpretation | None = None
    vcf_error: str | None = None
    if parent.vcf_bytes is not None:
        try:
            vcf_parsed = parse_vcf_bytes(parent.vcf_bytes, source=parent.vcf_filename or f"{parent.role}.vcf")
            vcf_interp = interpret_parsed(vcf_parsed)
        except (VCFError, GenotypeConsistencyError) as exc:
            vcf_error = str(exc)

    vcf_dip = vcf_interp.diplotype if (vcf_interp is not None and vcf_interp.interpretable) else None
    lab_dip = lab_interp.inferred_diplotype

    supporting: list[str] = list(lab_interp.evidence_notes)
    limitations: list[str] = list(lab_interp.limitations)
    missing: list[str] = []
    if parent.lab is None:
        missing.append("HPLC/haemoglobin electrophoresis report")
    elif lab_interp.missing_parameters:
        missing.append(f"Lab fields: {', '.join(lab_interp.missing_parameters)}")
    if parent.vcf_bytes is None:
        missing.append("VCF genetic file (optional when unambiguous HPLC is present)")
    elif vcf_error:
        limitations.append(f"VCF error: {vcf_error}")
    elif vcf_interp is not None and not vcf_interp.interpretable:
        limitations.extend(vcf_interp.issues)
        missing.append("Passing QC calls for HBB loci (rs334 / rs33930165) in VCF")

    if parent.family_history_status and parent.family_history_status != "Unknown":
        supporting.append(f"Reported family history ({parent.family_history_status}; context only, not diagnostic).")

    conflict = False
    specialist = False
    established: str | None = None
    status: EvidenceStatus
    usable_dosages: dict[str, int | None] | None = None

    if vcf_dip is not None and lab_dip is not None:
        if vcf_dip != lab_dip:
            conflict = True
            specialist = True
            status = EvidenceStatus.CONFLICTING
            limitations.append(
                f"CONFLICT: HPLC/laboratory pattern suggests Hb{lab_dip}, whereas VCF calls Hb{vcf_dip}. "
                "Do not rely on either alone until resolved by specialist review and repeat testing."
            )
        else:
            established = vcf_dip
            status = EvidenceStatus.CONFIRMED_GENETIC
            supporting.append(f"VCF genetics and HPLC/laboratory evidence both concur on Hb{established}.")
            usable_dosages = vcf_parsed.dosages(usable_only=True) if vcf_parsed else _diplotype_to_hbb_dosages(established)
    elif vcf_dip is not None:
        established = vcf_dip
        status = EvidenceStatus.CONFIRMED_GENETIC
        supporting.append(f"VCF HBB loci passed QC and establish Hb{established}.")
        if lab_interp.requires_specialist_review and parent.lab is not None and parent.lab.has_any_hplc_fraction():
            status = EvidenceStatus.REQUIRES_SPECIALIST_REVIEW
            specialist = True
            limitations.append("HPLC findings could not be cleanly reconciled with simple HBB diplotypes; review recommended.")
        usable_dosages = vcf_parsed.dosages(usable_only=True) if vcf_parsed else _diplotype_to_hbb_dosages(established)
    elif lab_dip is not None:
        established = lab_dip
        status = EvidenceStatus.CONFIRMED_LAB
        limitations.append("Established from HPLC/laboratory fractions without confirmatory HBB VCF sequencing.")
        usable_dosages = _diplotype_to_hbb_dosages(established)
    else:
        status = (
            EvidenceStatus.REQUIRES_SPECIALIST_REVIEW
            if lab_interp.status == EvidenceStatus.REQUIRES_SPECIALIST_REVIEW
            else EvidenceStatus.INCOMPLETE
        )
        specialist = True
        limitations.append("Parental HBB genotype cannot be established from the supplied evidence.")

    label = DIPLOTYPE_INFO[established]["label"] if established else None
    return ParentEvidenceAssessment(
        role=parent.role,
        parent_id=parent.parent_id or parent.role,
        established_diplotype=established,
        diplotype_label=label,
        status=status,
        lab_interpretation=lab_interp,
        vcf_parsed=vcf_parsed,
        vcf_interpretation=vcf_interp,
        vcf_error=vcf_error,
        supporting_evidence=tuple(supporting),
        limitations=tuple(limitations),
        missing_information=tuple(missing),
        conflict_detected=conflict,
        requires_specialist_review=specialist,
        usable_dosages=usable_dosages,
    )


@dataclass(frozen=True)
class PunnettCell:
    """One cell in the 2x2 Mendelian Punnett square."""

    mother_allele: str
    father_allele: str
    offspring_diplotype: str
    label: str
    category: str  # unaffected | carrier | sickle_cell_disease | hbc_disease


@dataclass(frozen=True)
class CoupleInput:
    """Couple assessment metadata and both biological parents."""

    couple_id: str
    pathway: str  # "planning" or "pregnant"
    mother: ParentInput
    father: ParentInput
    gestational_age_weeks: float | None = None
    previous_pregnancies: int = 0
    previous_affected_children: int = 0
    is_synthetic_demo: bool = False


@dataclass(frozen=True)
class CoupleInheritanceResult:
    """Complete couple inheritance assessment with Punnett square and safeguards."""

    couple_id: str
    pathway: str
    gestational_age_weeks: float | None
    previous_pregnancies: int
    previous_affected_children: int
    is_synthetic_demo: bool
    mother_assessment: ParentEvidenceAssessment
    father_assessment: ParentEvidenceAssessment
    calculable: bool
    requires_specialist_review: bool
    status_summary: str
    offspring_risk: OffspringRisk | None
    punnett_square: tuple[tuple[PunnettCell, PunnettCell], tuple[PunnettCell, PunnettCell]] | None
    plain_explanation: str
    counselling_recommendations: tuple[str, ...]
    limitations: tuple[str, ...]
    disclaimer: str = DISCLAIMER


def _cell_category(diplotype: str) -> str:
    if diplotype == "AA":
        return "unaffected"
    if diplotype in ("AS", "AC"):
        return "carrier"
    if diplotype in ("SS", "SC"):
        return "sickle_cell_disease"
    return "hbc_disease"


def build_punnett_square(
    mother_diplotype: str, father_diplotype: str
) -> tuple[tuple[PunnettCell, PunnettCell], tuple[PunnettCell, PunnettCell]]:
    """Construct a dynamic 2x2 Punnett square from canonical parental diplotypes."""
    for dip in (mother_diplotype, father_diplotype):
        if dip not in DIPLOTYPE_INFO or len(dip) != 2:
            raise ValueError(f"Unsupported diplotype for 2x2 Punnett square: {dip!r}")
    rows: list[tuple[PunnettCell, PunnettCell]] = []
    for m_allele in mother_diplotype:
        cells: list[PunnettCell] = []
        for f_allele in father_diplotype:
            child_dip = "".join(sorted((m_allele, f_allele), key="ASC".index))
            cells.append(
                PunnettCell(
                    mother_allele=m_allele,
                    father_allele=f_allele,
                    offspring_diplotype=child_dip,
                    label=DIPLOTYPE_INFO[child_dip]["label"],
                    category=_cell_category(child_dip),
                )
            )
        rows.append((cells[0], cells[1]))
    return (rows[0], rows[1])


def assess_couple_inheritance(couple: CoupleInput) -> CoupleInheritanceResult:
    """Assess both parents' evidence and compute Mendelian offspring inheritance."""
    if couple.pathway not in ("planning", "pregnant"):
        raise ValueError(f"pathway must be 'planning' or 'pregnant', got {couple.pathway!r}")

    m_res = assess_parent_evidence(couple.mother)
    f_res = assess_parent_evidence(couple.father)

    combined_limits: list[str] = [
        "Parental inheritance probabilities apply to each pregnancy independently and do NOT establish an unborn child's actual genotype.",
        "Beta-thalassaemia alleles, alpha-thalassaemia co-inheritance, de novo variants, and germline mosaicism are not quantitatively modelled.",
    ]
    if m_res.limitations:
        combined_limits.extend(f"Mother: {item}" for item in m_res.limitations)
    if f_res.limitations:
        combined_limits.extend(f"Father: {item}" for item in f_res.limitations)

    specialist_needed = m_res.requires_specialist_review or f_res.requires_specialist_review
    if m_res.established_diplotype is None or f_res.established_diplotype is None:
        reasons: list[str] = []
        if m_res.conflict_detected or f_res.conflict_detected:
            reasons.append("conflicting laboratory and genetic evidence")
        if m_res.established_diplotype is None:
            reasons.append(f"mother's HBB genotype is {m_res.status.value.lower()}")
        if f_res.established_diplotype is None:
            reasons.append(f"father's HBB genotype is {f_res.status.value.lower()}")
        summary = f"Inheritance calculation withheld: {', '.join(reasons)}."
        recs = [
            "Obtain confirmatory haemoglobin electrophoresis/HPLC and/or targeted HBB genetic testing for both biological parents.",
            "Refer to a certified genetic counsellor or haematologist to resolve incomplete or conflicting findings before interpreting pregnancy risk.",
        ]
        if couple.pathway == "pregnant":
            recs.append(
                "Because this couple is currently pregnant, expedite specialist genetic counselling regarding parental testing and diagnostic options."
            )
        return CoupleInheritanceResult(
            couple_id=couple.couple_id,
            pathway=couple.pathway,
            gestational_age_weeks=couple.gestational_age_weeks,
            previous_pregnancies=couple.previous_pregnancies,
            previous_affected_children=couple.previous_affected_children,
            is_synthetic_demo=couple.is_synthetic_demo,
            mother_assessment=m_res,
            father_assessment=f_res,
            calculable=False,
            requires_specialist_review=True,
            status_summary=summary,
            offspring_risk=None,
            punnett_square=None,
            plain_explanation=(
                "A definitive Mendelian offspring probability cannot be generated because one or both "
                "parents lack an unambiguous established HBB genotype."
            ),
            counselling_recommendations=tuple(recs),
            limitations=tuple(dict.fromkeys(combined_limits)),
        )

    assert m_res.usable_dosages is not None and f_res.usable_dosages is not None
    # Reuse the existing Mendelian + polygenic engine in src/vcf_parser.py
    risk = compute_offspring_risk(m_res.usable_dosages, f_res.usable_dosages)
    # Cross-check directly against offspring_hbb_distribution
    _ = offspring_hbb_distribution(m_res.established_diplotype, f_res.established_diplotype)
    punnett = build_punnett_square(m_res.established_diplotype, f_res.established_diplotype)

    scd_pct = risk.p_sickle_cell_disease * 100
    carrier_pct = risk.p_carrier * 100
    unaff_pct = risk.p_unaffected * 100
    plain = (
        f"Mother has established genotype Hb{m_res.established_diplotype} and Father has established "
        f"genotype Hb{f_res.established_diplotype}. In each pregnancy, there is a {scd_pct:g}% "
        f"probability of sickle cell disease (HbSS/HbSC), a {carrier_pct:g}% probability of a "
        f"healthy carrier state (HbAS/HbAC), and a {unaff_pct:g}% probability of an unaffected "
        f"non-carrier (HbAA). This is a per-pregnancy Mendelian probability—not a fetal diagnosis."
    )

    recs = [
        "Discuss these Mendelian probabilities with a certified genetic counsellor or clinical haematologist.",
        "Remember that each pregnancy is an independent event; previous children do not change the probability for future pregnancies.",
    ]
    if couple.pathway == "pregnant":
        ga_note = (
            f" (reported gestational age: {couple.gestational_age_weeks:g} weeks)"
            if couple.gestational_age_weeks is not None
            else ""
        )
        recs.append(
            f"Current pregnancy{ga_note}: parental screening alone cannot determine the fetus's actual genotype. "
            "If the couple wishes to know the fetal genotype during pregnancy, discuss clinician-directed prenatal "
            "diagnostic testing (such as chorionic villus sampling [CVS] or amniocentesis) with an obstetrician/genetic counsellor."
        )
    else:
        recs.append(
            "Preconception planning: review reproductive options (natural conception with early prenatal diagnosis/newborn screening, "
            "or preimplantation genetic testing where appropriate) with a genetic counsellor."
        )
    if specialist_needed:
        recs.insert(0, "Specialist review flagged due to additional laboratory/evidence notes.")

    return CoupleInheritanceResult(
        couple_id=couple.couple_id,
        pathway=couple.pathway,
        gestational_age_weeks=couple.gestational_age_weeks,
        previous_pregnancies=couple.previous_pregnancies,
        previous_affected_children=couple.previous_affected_children,
        is_synthetic_demo=couple.is_synthetic_demo,
        mother_assessment=m_res,
        father_assessment=f_res,
        calculable=True,
        requires_specialist_review=specialist_needed,
        status_summary=risk.summary,
        offspring_risk=risk,
        punnett_square=punnett,
        plain_explanation=plain,
        counselling_recommendations=tuple(recs),
        limitations=tuple(dict.fromkeys(combined_limits)),
    )


def synthetic_demo_couple() -> CoupleInput:
    """Return a clearly labelled synthetic HbAS x HbAS couple for demonstrations."""
    return CoupleInput(
        couple_id="SYNTHETIC_DEMO_CP001",
        pathway="pregnant",
        gestational_age_weeks=12.0,
        previous_pregnancies=0,
        previous_affected_children=0,
        is_synthetic_demo=True,
        mother=ParentInput(
            role="Mother",
            parent_id="SYNTH_MOTHER_AS",
            age=27,
            family_history_status="Confirmed carrier",
            family_history_notes="Synthetic demo record: maternal sibling reported as HbAS carrier.",
            lab=LabReportInput(
                HbA_pct=58.2,
                HbA2_pct=2.7,
                HbF_pct=0.9,
                HbS_pct=38.2,
                HbC_pct=0.0,
                Hb_gdl=12.4,
                MCV_fl=84.0,
                MCH_pg=28.5,
                retic_pct=1.4,
                bilirubin_mgdl=0.7,
                test_date="2026-11-15",
                lab_source="Synthetic Demo HPLC Lab",
                reported_interpretation="HbAS (Sickle Cell Trait) — SYNTHETIC DEMO",
            ),
        ),
        father=ParentInput(
            role="Father",
            parent_id="SYNTH_FATHER_AS",
            age=29,
            family_history_status="Reported family history",
            family_history_notes="Synthetic demo record: paternal cousin reported to have sickle cell trait.",
            lab=LabReportInput(
                HbA_pct=57.5,
                HbA2_pct=2.8,
                HbF_pct=0.8,
                HbS_pct=38.9,
                HbC_pct=0.0,
                Hb_gdl=14.1,
                MCV_fl=86.0,
                MCH_pg=29.2,
                retic_pct=1.2,
                bilirubin_mgdl=0.8,
                test_date="2026-11-16",
                lab_source="Synthetic Demo HPLC Lab",
                reported_interpretation="HbAS (Sickle Cell Trait) — SYNTHETIC DEMO",
            ),
        ),
    )
