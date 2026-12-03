"""Central configuration for the Sickle Cell Genetic Risk Assessment project.

This module is the *single source of truth* for:

* the genomic variant panel (GRCh38 coordinates, alleles, gene, role),
* modifier effect sizes used both by the synthetic cohort generator and by the
  deterministic rule engine,
* curated ACMG/AMP evidence codes,
* class labels, feature/leakage column lists, QC defaults, and project paths.

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.** Nothing in this package is a
   medical device or a validated clinical tool.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
VCF_DIR: Final[Path] = DATA_DIR / "vcf"
COHORT_DIR: Final[Path] = DATA_DIR / "cohort"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"

# --------------------------------------------------------------------------- #
# Ethics / labelling
# --------------------------------------------------------------------------- #
GENOME_BUILD: Final[str] = "GRCh38"

DISCLAIMER: Final[str] = (
    "RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY. This software is not a medical "
    "device, has not been clinically validated, and was developed using SYNTHETIC "
    "data. It must not be used for diagnosis, treatment, or reproductive "
    "decisions. Consult a certified genetic counsellor / haematologist."
)


# --------------------------------------------------------------------------- #
# Variant panel
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VariantSpec:
    """One variant of the targeted panel.

    ``ref`` / ``alt`` are on the **forward (plus) strand of GRCh38**, as they
    appear in a VCF. *HBB* lies on the minus strand, so the coding-strand change
    ``c.20A>T`` (HbS) appears in VCF as ``T>A``.

    Attributes:
        rsid: dbSNP identifier.
        chrom: Chromosome without the ``chr`` prefix.
        pos: 1-based GRCh38 position.
        ref: Reference allele (forward strand).
        alt: Alternate (effect) allele (forward strand).
        gene: HGNC gene symbol.
        role: ``"pathogenic"`` (Mendelian locus) or ``"modifier"`` (HbF modifier).
        description: Human-readable description of what the ALT allele does.
        hgvs_c: HGVS coding change (empty for non-coding modifiers).
        hgvs_p: HGVS protein change using current numbering (empty if none).
        coords_verified: ``True`` if the coordinate was cross-checked against
            dbSNP/ClinVar by the author; ``False`` means *please verify* before
            using real data. Matching in the parser is rsID-first, so a wrong
            coordinate only triggers a warning.
    """

    rsid: str
    chrom: str
    pos: int
    ref: str
    alt: str
    gene: str
    role: str
    description: str
    hgvs_c: str = ""
    hgvs_p: str = ""
    coords_verified: bool = False
    hbf_raising_allele: str = ""

    @property
    def vcf_chrom(self) -> str:
        """Chromosome name in UCSC style (``chr11``) as used in GRCh38 VCFs."""
        return f"chr{self.chrom}"

    @property
    def dosage_column(self) -> str:
        """Column name used for this variant's ALT-allele dosage."""
        return f"{self.rsid}_dosage"

    @property
    def protective_dosage_column(self) -> str:
        """Column name used for this modifier's HbF-raising (protective) dosage."""
        return f"{self.rsid}_protective_dosage"


PANEL: Final[tuple[VariantSpec, ...]] = (
    VariantSpec(
        rsid="rs334", chrom="11", pos=5227002, ref="T", alt="A", gene="HBB",
        role="pathogenic",
        description="HbS: Glu6Val (legacy numbering); sickle haemoglobin allele",
        hgvs_c="c.20A>T", hgvs_p="p.Glu7Val", coords_verified=True,
    ),
    VariantSpec(
        rsid="rs33930165", chrom="11", pos=5227003, ref="C", alt="T", gene="HBB",
        role="pathogenic",
        description="HbC: Glu6Lys (legacy numbering); haemoglobin C allele",
        hgvs_c="c.19G>A", hgvs_p="p.Glu7Lys", coords_verified=True,
    ),
    VariantSpec(
        rsid="rs1427407", chrom="2", pos=60490908, ref="T", alt="G", gene="BCL11A",
        role="modifier",
        description="BCL11A erythroid-enhancer SNP; T is GRCh38 REF (raises HbF), G is ALT",
        coords_verified=True,
        hbf_raising_allele="T",
    ),
    VariantSpec(
        rsid="rs766432", chrom="2", pos=60492835, ref="C", alt="A", gene="BCL11A",
        role="modifier",
        description="BCL11A intronic SNP (in LD with rs1427407); C is GRCh38 REF (raises HbF), A is ALT",
        coords_verified=True,
        hbf_raising_allele="C",
    ),
    VariantSpec(
        rsid="rs9399137", chrom="6", pos=135097880, ref="T", alt="C", gene="HBS1L-MYB",
        role="modifier",
        description="HBS1L-MYB intergenic (HMIP-2) SNP; C allele raises HbF",
        coords_verified=True,
        hbf_raising_allele="C",
    ),
)

VARIANTS_BY_RSID: Final[dict[str, VariantSpec]] = {v.rsid: v for v in PANEL}
PANEL_RSIDS: Final[tuple[str, ...]] = tuple(v.rsid for v in PANEL)
HBB_RSIDS: Final[tuple[str, str]] = ("rs334", "rs33930165")
MODIFIER_RSIDS: Final[tuple[str, ...]] = tuple(
    v.rsid for v in PANEL if v.role == "modifier"
)

# GRCh38 contig lengths for the VCF header.
CONTIG_LENGTHS: Final[dict[str, int]] = {
    "chr2": 242_193_529,
    "chr6": 170_805_979,
    "chr11": 135_086_622,
}

# --------------------------------------------------------------------------- #
# Polygenic HbF modifier model (GWAS-derived, HbF-raising allele)
# --------------------------------------------------------------------------- #
#: Assumed SD of ln(HbF %) in HbSS sickle cell anaemia, used to convert
#: inverse-normalised GWAS betas (SD units) to ln(HbF %) units.
ASSUMED_SD_LN_HBF: Final[float] = 0.70

#: Per-HbF-RAISING-allele additive effect on ``ln(HbF %)`` in HbSS patients.
#: Derived from GWAS Catalog v2 associations (PMID 42816612) converted via
#: ``beta_ln = beta_sd * ASSUMED_SD_LN_HBF``:
#:   * rs1427407 (T, REF): +0.5357 SD * 0.70 = 0.375 -> 0.38 (primary BCL11A locus)
#:   * rs766432  (C, REF): marginal +0.3364 SD * 0.70 = 0.24, but r^2 = 0.79 with
#:     rs1427407 in AFR; assigned small conditional residual 0.04 to avoid LD double-counting.
#:   * rs9399137 (C, ALT): +0.3357 SD * 0.70 = 0.235 -> 0.24 (HBS1L-MYB HMIP-2)
MODIFIER_LOG_HBF_EFFECT: Final[dict[str, float]] = {
    "rs1427407": 0.38,
    "rs766432": 0.04,
    "rs9399137": 0.24,
}


def protective_dosage(rsid: str, alt_dosage: int | None) -> int | None:
    """Return the count (0-2) of the HbF-raising (protective) allele.

    When ``hbf_raising_allele`` is the GRCh38 REF allele (as at ``rs1427407``
    and ``rs766432``), this returns ``2 - alt_dosage``. When it is the ALT
    allele (``rs9399137``), it returns ``alt_dosage`` unchanged.
    """
    if alt_dosage is None:
        return None
    if alt_dosage not in (0, 1, 2):
        raise ValueError(f"alt_dosage for {rsid} must be 0, 1, or 2; got {alt_dosage}")
    spec = VARIANTS_BY_RSID[rsid]
    if not spec.hbf_raising_allele:
        raise ValueError(f"{rsid} does not define an hbf_raising_allele")
    if spec.hbf_raising_allele == spec.alt:
        return alt_dosage
    if spec.hbf_raising_allele == spec.ref:
        return 2 - alt_dosage
    raise ValueError(
        f"{rsid}: hbf_raising_allele={spec.hbf_raising_allele!r} matches neither "
        f"ref={spec.ref!r} nor alt={spec.alt!r}"
    )


#: Cut-offs on the weighted protective score (sum of beta * protective_dosage).
#: score < lo -> "unfavourable", lo <= score < hi -> "intermediate", >= hi -> "favourable".
MODIFIER_TIER_CUTOFFS: Final[tuple[float, float]] = (0.25, 0.60)

# --------------------------------------------------------------------------- #
# ACMG/AMP curation (illustrative; verify against ClinVar / ClinGen)
# --------------------------------------------------------------------------- #
CURATED_ACMG_EVIDENCE: Final[dict[str, tuple[str, ...]]] = {
    # PS3: well-established functional studies (HbS polymerisation / sickling)
    # PS4: prevalence significantly increased in affected vs controls
    # PP4: phenotype highly specific for a single-gene disease
    "rs334": ("PS3", "PS4", "PP4"),
    "rs33930165": ("PS3", "PS4", "PP4"),
}

# --------------------------------------------------------------------------- #
# Severity classes and ML column bookkeeping
# --------------------------------------------------------------------------- #
SEVERITY_LABELS: Final[dict[int, str]] = {
    0: "Wild-Type / Low risk",
    1: "Carrier / Trait",
    2: "Moderate / Compensated risk",
    3: "High vaso-occlusive risk",
}

LAB_COLUMNS: Final[tuple[str, ...]] = ("HbF_pct", "Hb_gdl", "MCV_fl", "retic_pct")
ALT_DOSAGE_COLUMNS: Final[tuple[str, ...]] = tuple(
    v.dosage_column for v in PANEL
)
PROTECTIVE_DOSAGE_COLUMNS: Final[tuple[str, ...]] = tuple(
    VARIANTS_BY_RSID[r].protective_dosage_column for r in MODIFIER_RSIDS
)
GENOTYPE_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "rs334_dosage",
    "rs33930165_dosage",
    "rs1427407_protective_dosage",
    "rs766432_protective_dosage",
    "rs9399137_protective_dosage",
)
#: Columns a model may legitimately use as input (higher modifier = more protective).
FEATURE_COLUMNS: Final[tuple[str, ...]] = GENOTYPE_FEATURE_COLUMNS + LAB_COLUMNS
TARGET_COLUMN: Final[str] = "severity_class"
#: Columns that must NEVER be fed to a model (labels-in-disguise or unobservable).
LEAKAGE_COLUMNS: Final[tuple[str, ...]] = (
    "severity_latent",
    "voc_per_year",
    "hbb_diplotype",
    "hbs_haplotype",
    "sampling_weight",
)

# --------------------------------------------------------------------------- #
# VCF QC defaults
# --------------------------------------------------------------------------- #
DEFAULT_MIN_DP: Final[int] = 10
DEFAULT_MIN_GQ: Final[int] = 20
