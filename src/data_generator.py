"""Synthetic genomic cohort + VCF test-file generator.

Generates

* a **population-calibrated synthetic cohort** (default 4,000 samples) with
  Hardy-Weinberg genotypes, linkage disequilibrium between the two *BCL11A*
  SNPs, ancestry-specific allele frequencies, HbS beta-globin-haplotype
  backgrounds, and clinically-shaped correlations between modifier SNPs, HbF %,
  haematology and severity; and
* realistic **VCF v4.2 / GRCh38** files for five patient profiles, a parental
  pair for carrier screening, and a deliberately defective file for QC demos.

Usage::

    python -m src.data_generator --n 4000 --seed 42 --mode enriched

Statistical model (summary)
---------------------------
1. Ancestry mixture: five populations with illustrative allele frequencies.
2. HBB diplotype ~ population Hardy-Weinberg (``population`` mode) or a clinic-
   enriched quota (``enriched`` mode, default) with ``sampling_weight`` to
   re-weight to the population. Ancestry is drawn from its Bayesian posterior
   given the diplotype, so enrichment does not distort ancestry composition.
3. Modifier SNPs: two-locus haplotype sampling gives exact HW proportions and a
   chosen LD (r) between rs1427407 and rs766432; rs9399137 (chr6) is independent.
4. ``ln(HbF)`` = diplotype baseline + additive modifier effects + HbS haplotype
   effect + noise. Hb, MCV, reticulocytes depend on diplotype and HbF.
5. Severity: a latent score from HbF, Hb, reticulocytes plus unmeasured noise is
   thresholded into class 2 vs 3 for HbSS/HbSC.

.. important::
   The severity label is a **simulated construct** derived from the same
   variables the model sees. High model AUC on this data demonstrates the
   pipeline, *not* clinical validity. All allele frequencies and effect sizes are
   illustrative, not estimates from real cohorts.

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.**
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    COHORT_DIR,
    CONTIG_LENGTHS,
    DATA_DIR,
    DISCLAIMER,
    GENOME_BUILD,
    MODIFIER_LOG_HBF_EFFECT,
    PANEL,
    VARIANTS_BY_RSID,
    VCF_DIR,
    protective_dosage,
)

logger = logging.getLogger(__name__)

GENERATOR_VERSION = "1.0.0"
DIPLOTYPES: tuple[str, ...] = ("AA", "AS", "AC", "SS", "SC", "CC")

#: Clinic-enriched target diplotype mix (sums to 1).
ENRICHED_QUOTA: dict[str, float] = {
    "AA": 0.30, "AS": 0.25, "AC": 0.04, "SS": 0.25, "SC": 0.12, "CC": 0.04,
}

#: Latent-severity threshold above which HbSS/HbSC is class 3; HbSC gets an offset.
SEVERITY_THRESHOLD = 0.0
SC_SEVERITY_OFFSET = -0.4

HBS_HAPLOTYPE_LOG_HBF: dict[str, float] = {
    "Benin": 0.0, "Bantu": -0.10, "Senegal": 0.40,
    "Arab-Indian": 0.50, "Cameroon": -0.05, "Atypical": 0.05,
}


# =========================================================================== #
# Population definitions
# =========================================================================== #
@dataclass(frozen=True)
class PopulationProfile:
    """1000 Genomes GRCh38 allele frequencies for one super-population.

    Frequencies of the three modifier SNPs refer to the **HbF-raising
    (protective) allele**: ``rs1427407-T`` (REF), ``rs766432-C`` (REF), and
    ``rs9399137-C`` (ALT). ``bcl11a_ld_r`` is the allelic correlation *r*
    between rs1427407 and rs766432 (``r^2 ~ 0.79`` in AFR).
    """

    name: str
    description: str
    weight: float
    p_s: float
    p_c: float
    p_rs1427407: float
    p_rs766432: float
    p_rs9399137: float
    bcl11a_ld_r: float
    haplotype_probs: Mapping[str, float]

    def __post_init__(self) -> None:
        if abs(sum(self.haplotype_probs.values()) - 1.0) > 1e-9:
            raise ValueError(f"{self.name}: haplotype probabilities must sum to 1")
        if self.p_s + self.p_c >= 1.0:
            raise ValueError(f"{self.name}: p_s + p_c must be < 1")


POPULATIONS: tuple[PopulationProfile, ...] = (
    PopulationProfile("AFR", "1000G African (N=661 unrelated)", 0.50, 0.0998, 0.0129,
                      0.2375, 0.2693, 0.0416, 0.89,
                      {"Benin": 0.55, "Senegal": 0.12, "Cameroon": 0.08, "Bantu": 0.15, "Atypical": 0.10}),
    PopulationProfile("AMR", "1000G Admixed American (N=347 unrelated)", 0.15, 0.0072, 0.0000,
                      0.2262, 0.2320, 0.1484, 0.89,
                      {"Benin": 0.50, "Bantu": 0.25, "Senegal": 0.12, "Atypical": 0.13}),
    PopulationProfile("SAS", "1000G South Asian (N=489 unrelated)", 0.15, 0.0000, 0.0000,
                      0.1196, 0.1299, 0.1053, 0.89,
                      {"Arab-Indian": 0.75, "Benin": 0.05, "Atypical": 0.20}),
    PopulationProfile("EUR", "1000G European (N=503 unrelated)", 0.10, 0.0000, 0.0000,
                      0.1511, 0.1541, 0.2624, 0.89,
                      {"Benin": 0.60, "Arab-Indian": 0.20, "Atypical": 0.20}),
    PopulationProfile("EAS", "1000G East Asian (N=504 unrelated)", 0.10, 0.0000, 0.0000,
                      0.2560, 0.2599, 0.2440, 0.89,
                      {"Benin": 0.50, "Arab-Indian": 0.25, "Atypical": 0.25}),
)


def _diplotype_probs(p_s: float, p_c: float) -> dict[str, float]:
    """Hardy-Weinberg HBB diplotype probabilities for alleles A, S, C."""
    p_a = 1.0 - p_s - p_c
    return {
        "AA": p_a * p_a, "AS": 2 * p_a * p_s, "AC": 2 * p_a * p_c,
        "SS": p_s * p_s, "SC": 2 * p_s * p_c, "CC": p_c * p_c,
    }


def _joint_matrix() -> tuple[np.ndarray, np.ndarray]:
    """Joint P(population, diplotype) matrix [pops x 6] and its diplotype marginal."""
    joint = np.array(
        [[pop.weight * _diplotype_probs(pop.p_s, pop.p_c)[d] for d in DIPLOTYPES]
         for pop in POPULATIONS]
    )
    joint = joint / joint.sum()
    return joint, joint.sum(axis=0)


# =========================================================================== #
# Genotype simulation
# =========================================================================== #
def _sample_two_locus_dosages(
    rng: np.random.Generator, n: int, p1: float, p2: float, r: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ALT dosages at two SNPs in LD by sampling two haplotypes per person.

    Haplotype frequencies come from D = r * sqrt(p1 q1 p2 q2), clipped to the
    feasible range. Because each individual is two independent haplotype draws,
    genotype frequencies follow Hardy-Weinberg exactly.
    """
    q1, q2 = 1 - p1, 1 - p2
    d_max = min(p1 * q2, q1 * p2)
    d_min = max(-p1 * p2, -q1 * q2)
    d = float(np.clip(r * np.sqrt(p1 * q1 * p2 * q2), d_min, d_max))
    # order: (locus1, locus2) = 00, 01, 10, 11
    probs = np.array([q1 * q2 + d, q1 * p2 - d, p1 * q2 - d, p1 * p2 + d])
    probs = np.clip(probs, 0.0, None)
    probs /= probs.sum()
    haps = rng.choice(4, size=(n, 2), p=probs)
    allele1, allele2 = haps >> 1, haps & 1
    return allele1.sum(axis=1), allele2.sum(axis=1)


def _assign_hbs_haplotypes(
    rng: np.random.Generator, pop: PopulationProfile, s_dosage: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a beta-globin haplotype for each HbS chromosome.

    Returns:
        (labels, effect) where ``labels`` is a string per person ("NA" if no HbS)
        and ``effect`` is the *unscaled mean* haplotype effect on ln(HbF) over the
        person's HbS chromosomes (0 if none).
    """
    names = list(pop.haplotype_probs)
    probs = np.array([pop.haplotype_probs[k] for k in names])
    n = len(s_dosage)
    hap1 = np.array(names, dtype=object)[rng.choice(len(names), size=n, p=probs)]
    hap2 = np.array(names, dtype=object)[rng.choice(len(names), size=n, p=probs)]
    labels = np.full(n, "NA", dtype=object)
    effect = np.zeros(n)
    eff1 = np.array([HBS_HAPLOTYPE_LOG_HBF[h] for h in hap1])
    eff2 = np.array([HBS_HAPLOTYPE_LOG_HBF[h] for h in hap2])
    one, two = s_dosage == 1, s_dosage == 2
    labels[one] = hap1[one]
    labels[two] = [f"{a}/{b}" for a, b in zip(hap1[two], hap2[two])]
    effect[one] = eff1[one]
    effect[two] = (eff1[two] + eff2[two]) / 2
    return labels, effect


# =========================================================================== #
# Phenotype simulation
# =========================================================================== #
_HBF_MEDIAN = {"AA": 0.45, "AS": 0.70, "AC": 0.55, "CC": 1.2, "SC": 2.6, "SS": 6.0}
_HBF_MOD_SCALE = {"AA": 0.4, "AS": 0.4, "AC": 0.4, "CC": 0.4, "SC": 0.7, "SS": 1.0}
_HBF_SD = {"AA": 0.35, "AS": 0.35, "AC": 0.35, "CC": 0.35, "SC": 0.40, "SS": 0.40}
_HB_FEMALE = {"AA": 13.2, "AS": 13.0, "AC": 12.7, "CC": 11.4, "SC": 10.6, "SS": 7.8}
_HB_MALE_BONUS = {"AA": 1.8, "AS": 1.7, "AC": 1.6, "CC": 0.8, "SC": 0.6, "SS": 0.4}
_HB_SD = {"AA": 1.0, "AS": 1.0, "AC": 1.1, "CC": 0.9, "SC": 1.0, "SS": 0.9}
_MCV_MEAN = {"AA": 89.0, "AS": 87.0, "AC": 85.0, "CC": 73.0, "SC": 80.0, "SS": 86.0}
_MCV_SD = {"AA": 4.5, "AS": 5.0, "AC": 5.0, "CC": 5.0, "SC": 6.0, "SS": 6.0}
_RETIC_MEDIAN = {"AA": 1.1, "AS": 1.2, "AC": 1.3, "CC": 3.5, "SC": 4.2, "SS": 9.5}
_RETIC_SD = {"AA": 0.30, "AS": 0.30, "AC": 0.30, "CC": 0.30, "SC": 0.40, "SS": 0.35}
_HB_HBF_COEF = {"SS": 0.045, "SC": 0.05}
_HBF_REF = {"SS": 7.0, "SC": 2.6}
_RETIC_HB_REF = {"SS": 8.0, "SC": 10.8}


def _table(dip: pd.Series, mapping: Mapping[str, float], default: float = 0.0) -> np.ndarray:
    return dip.map(mapping).fillna(default).to_numpy(dtype=float)


def _simulate_phenotypes(
    rng: np.random.Generator, df: pd.DataFrame, hap_effect: np.ndarray
) -> pd.DataFrame:
    """Add sex, HbF, Hb, MCV, reticulocytes, latent severity, VOC rate and class."""
    n = len(df)
    dip = df["hbb_diplotype"]
    if "sex" in df.columns and df["sex"].isin(["M", "F"]).all():
        male = (df["sex"] == "M").to_numpy()
    else:
        male = rng.random(n) < 0.5
    out = df.copy()
    out["sex"] = np.where(male, "M", "F")

    shift = np.zeros(n)
    for rsid, beta in MODIFIER_LOG_HBF_EFFECT.items():
        shift += beta * df[VARIANTS_BY_RSID[rsid].protective_dosage_column].to_numpy()

    is_ss = (dip == "SS").to_numpy()
    is_sc = (dip == "SC").to_numpy()
    hap_scaled = np.where(is_ss, hap_effect, np.where(is_sc, 0.5 * hap_effect, 0.0))

    log_hbf = (
        np.log(_table(dip, _HBF_MEDIAN))
        + _table(dip, _HBF_MOD_SCALE) * shift
        + hap_scaled
        + rng.normal(0.0, _table(dip, _HBF_SD))
    )
    hbf = np.clip(np.exp(log_hbf), 0.1, 40.0)

    hb = (
        _table(dip, _HB_FEMALE)
        + male * _table(dip, _HB_MALE_BONUS)
        + _table(dip, _HB_HBF_COEF) * (hbf - _table(dip, _HBF_REF))
        + rng.normal(0.0, _table(dip, _HB_SD))
    )
    hb = np.clip(hb, 4.5, 18.5)

    mcv = (
        _table(dip, _MCV_MEAN)
        + 0.30 * (hbf - 7.0) * is_ss
        + rng.normal(0.0, _table(dip, _MCV_SD))
    )
    mcv = np.clip(mcv, 55.0, 115.0)

    retic = np.exp(
        np.log(_table(dip, _RETIC_MEDIAN))
        - 0.15 * (hb - _table(dip, _RETIC_HB_REF)) * (is_ss | is_sc)
        + rng.normal(0.0, _table(dip, _RETIC_SD))
    )
    retic = np.clip(retic, 0.2, 30.0)

    # Latent severity (affected genotypes only); unmeasured noise = alpha-thal, environment...
    sev = (
        -1.1 * np.log(hbf / 7.0)
        - 0.35 * (hb - 8.0)
        + 0.10 * (retic - 9.5)
        + rng.normal(0.0, 0.9, n)
        + np.where(is_sc, SC_SEVERITY_OFFSET, 0.0)
    )
    affected = is_ss | is_sc
    sev = np.where(affected, sev, np.nan)
    voc_rate = np.exp(0.3 + 0.55 * np.nan_to_num(sev))
    voc = np.where(affected, rng.poisson(voc_rate), 0)

    cls = np.select(
        [dip.eq("AA"), dip.isin(["AS", "AC"]), dip.eq("CC"), affected & (sev > SEVERITY_THRESHOLD)],
        [0, 1, 2, 3],
        default=2,
    )

    out["HbF_pct"] = np.round(hbf, 2)
    out["Hb_gdl"] = np.round(hb, 1)
    out["MCV_fl"] = np.round(mcv, 1)
    out["retic_pct"] = np.round(retic, 2)
    out["severity_latent"] = np.round(sev, 3)
    out["voc_per_year"] = voc.astype(int)
    out["severity_class"] = cls.astype(int)
    return out


# =========================================================================== #
# Cohort generation + validation
# =========================================================================== #
def generate_cohort(
    n_samples: int = 4000, seed: int = 42, mode: str = "enriched"
) -> pd.DataFrame:
    """Generate the synthetic cohort.

    Args:
        n_samples: Number of individuals (>= 100).
        seed: RNG seed for reproducibility.
        mode: ``"enriched"`` (clinic-like diplotype quota; use ``sampling_weight``
            to recover population frequencies) or ``"population"`` (diplotypes at
            Hardy-Weinberg population frequencies; very few HbSS).

    Returns:
        DataFrame with columns ``sample_id, population, sex, hbb_diplotype,
        hbs_haplotype, <rsID>_dosage x5, HbF_pct, Hb_gdl, MCV_fl, retic_pct,
        severity_latent, voc_per_year, severity_class, sampling_weight``.
    """
    if n_samples < 100:
        raise ValueError("n_samples must be >= 100")
    if mode not in ("enriched", "population"):
        raise ValueError("mode must be 'enriched' or 'population'")

    rng = np.random.default_rng(seed)
    joint, marginal = _joint_matrix()
    if mode == "enriched":
        dip_p = np.array([ENRICHED_QUOTA[d] for d in DIPLOTYPES])
        weights = marginal / dip_p
    else:
        dip_p, weights = marginal, np.ones(len(DIPLOTYPES))

    dip_idx = rng.choice(len(DIPLOTYPES), size=n_samples, p=dip_p)
    pop_idx = np.zeros(n_samples, dtype=int)
    for j in range(len(DIPLOTYPES)):
        mask = dip_idx == j
        if mask.any():
            posterior = joint[:, j] / joint[:, j].sum()
            pop_idx[mask] = rng.choice(len(POPULATIONS), size=int(mask.sum()), p=posterior)

    dip_names = np.array(DIPLOTYPES)[dip_idx]
    s_dos = np.array([d.count("S") for d in dip_names])
    c_dos = np.array([d.count("C") for d in dip_names])

    p1427, p766, p9399 = (np.zeros(n_samples, dtype=int) for _ in range(3))
    hap_label = np.full(n_samples, "NA", dtype=object)
    hap_effect = np.zeros(n_samples)
    for k, pop in enumerate(POPULATIONS):
        idx = np.flatnonzero(pop_idx == k)
        if idx.size == 0:
            continue
        a, b = _sample_two_locus_dosages(rng, idx.size, pop.p_rs1427407, pop.p_rs766432, pop.bcl11a_ld_r)
        p1427[idx], p766[idx] = a, b
        p9399[idx] = rng.binomial(2, pop.p_rs9399137, size=idx.size)
        lab, eff = _assign_hbs_haplotypes(rng, pop, s_dos[idx])
        hap_label[idx], hap_effect[idx] = lab, eff

    # Convert protective dosages to VCF ALT dosages (2 - prot when raising allele is REF)
    def _to_alt(rsid: str, prot: np.ndarray) -> np.ndarray:
        spec = VARIANTS_BY_RSID[rsid]
        return prot.copy() if spec.hbf_raising_allele == spec.alt else 2 - prot

    d1427 = _to_alt("rs1427407", p1427)
    d766 = _to_alt("rs766432", p766)
    d9399 = _to_alt("rs9399137", p9399)

    df = pd.DataFrame(
        {
            "sample_id": [f"SCD-{i + 1:06d}" for i in range(n_samples)],
            "population": np.array([p.name for p in POPULATIONS])[pop_idx],
            "hbb_diplotype": dip_names,
            "hbs_haplotype": hap_label,
            "rs334_dosage": s_dos,
            "rs33930165_dosage": c_dos,
            "rs1427407_dosage": d1427,
            "rs766432_dosage": d766,
            "rs9399137_dosage": d9399,
            "rs1427407_protective_dosage": p1427,
            "rs766432_protective_dosage": p766,
            "rs9399137_protective_dosage": p9399,
        }
    )
    df = _simulate_phenotypes(rng, df, hap_effect)
    df["sampling_weight"] = weights[dip_idx]

    order = [
        "sample_id", "population", "sex", "hbb_diplotype", "hbs_haplotype",
        "rs334_dosage", "rs33930165_dosage",
        "rs1427407_dosage", "rs766432_dosage", "rs9399137_dosage",
        "rs1427407_protective_dosage", "rs766432_protective_dosage", "rs9399137_protective_dosage",
        "HbF_pct", "Hb_gdl", "MCV_fl", "retic_pct",
        "severity_latent", "voc_per_year", "severity_class", "sampling_weight",
    ]
    df = df[order].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["sample_id"] = [f"SCD-{i + 1:06d}" for i in range(len(df))]
    return df


EXPECTED_1000G_UNREL_COUNTS: dict[str, int] = {
    "AFR": 661,
    "AMR": 347,
    "EAS": 504,
    "EUR": 503,
    "SAS": 489,
}
HYBRID_ADDED_SS = 1000
HYBRID_ADDED_SC = 500


def _infer_hbb_diplotype_series(s_dosage: pd.Series, c_dosage: pd.Series) -> np.ndarray:
    """Vectorised HBB diplotype derivation from rs334 (S) and rs33930165 (C) dosages."""
    s = s_dosage.to_numpy(dtype=int)
    c = c_dosage.to_numpy(dtype=int)
    out = np.full(len(s), "AA", dtype=object)
    out[(s == 1) & (c == 0)] = "AS"
    out[(s == 0) & (c == 1)] = "AC"
    out[(s == 2) & (c == 0)] = "SS"
    out[(s == 1) & (c == 1)] = "SC"
    out[(s == 0) & (c == 2)] = "CC"
    return out


def _read_vcf_unrel_counts(vcf_path: Path) -> dict[str, int] | None:
    """Extract expected unrelated sample counts from ``AN_<POP>_unrel`` VCF INFO tags."""
    if not vcf_path.is_file():
        return None
    with vcf_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            info_items = dict(item.split("=", 1) for item in cols[7].split(";") if "=" in item)
            counts = {
                pop: int(info_items[f"AN_{pop}_unrel"]) // 2
                for pop in EXPECTED_1000G_UNREL_COUNTS
                if f"AN_{pop}_unrel" in info_items
            }
            if len(counts) == len(EXPECTED_1000G_UNREL_COUNTS):
                return counts
    return None


def generate_hybrid_cohort(
    n_samples: int = 4000,
    seed: int = 42,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Build the 4,004-row real-1000G + resampled-affected hybrid cohort.

    Structure (always 2,504 real + 1,000 HbSS + 500 HbSC = 4,004 rows; ``n_samples``
    is accepted for CLI symmetry):

    1. Loads the canonical **2,504 unrelated** 1000 Genomes Phase 3 samples
       (AFR=661, AMR=347, EAS=504, EUR=503, SAS=489) listed in
       ``data/raw/1000g_2504_unrelated_samples.txt``, keeping their real genotypes
       for ``rs334``, ``rs33930165``, ``rs1427407``, ``rs766432``, and ``rs9399137``,
       real super-population, real PED sex, and ``genotype_source="1000G_real"``.
    2. Adds **1,000 HbSS** and **500 HbSC** rows by resampling (with replacement) the
       three modifier SNPs **only from the 661 real AFR unrelated rows**, assigning
       fresh unique synthetic ``sample_id`` values (``SYN-SS-0001``..``SYN-SS-1000``,
       ``SYN-SC-0001``..``SYN-SC-0500``), ``population="AFR"``, and
       ``genotype_source="1000G_real_modifiers_resampled"``.
    3. Sets ``sampling_weight`` so weighted frequencies reflect population rarity
       rather than treating the 1,500 synthetic affected rows as equally common:

       * Every real 1000G row receives ``sampling_weight = 1.0`` (total real weight = 2,504).
       * For each added affected class :math:`d \\in \\{\\text{SS}, \\text{SC}\\}`,
         we compute the Hardy-Weinberg expected count in the 2,504-sample real
         super-population mixture using the observed 1000G allele frequencies
         :math:`p_{S,p}, p_{C,p}` and sample counts :math:`N_p`:

         .. math::
            E_{\\text{HW}}[d] = \\sum_{p} N_p \\cdot P_{\\text{HW}}(d \\mid p_{S,p}, p_{C,p})

         and assign each of the :math:`N_{\\text{add}, d}` added rows weight:

         .. math::
            w_d = \\frac{E_{\\text{HW}}[d]}{N_{\\text{add}, d}}

         On the 2,504 unrelated 1000G panel (which contains 0 HbSS and 3 HbSC
         individuals), :math:`E_{\\text{HW}}[\\text{SS}] \\approx 6.608`
         (:math:`w_{\\text{SS}} \\approx 0.006608`) and
         :math:`E_{\\text{HW}}[\\text{SC}] \\approx 1.697`
         (:math:`w_{\\text{SC}} \\approx 0.003395`), preventing the 1,500 added
         affected rows from inflating affected prevalence from ~0.3-0.4% to 37.5%.
    4. Simulates phenotypes (``HbF_pct``, ``Hb_gdl``, ``MCV_fl``, ``retic_pct``,
       ``severity_latent``, ``voc_per_year``, ``severity_class``) for all 4,004 rows
       via :func:`_simulate_phenotypes` using GWAS-derived
       :data:`~src.config.MODIFIER_LOG_HBF_EFFECT`, and sets
       ``phenotype_source="modelled_from_GWAS_effects"``.
    """
    _ = n_samples  # Fixed canonical size: 2,504 real unrelated + 1,500 added = 4,004
    rng = np.random.default_rng(seed)
    raw_base = raw_dir or (DATA_DIR / "raw")

    dosage_path = raw_base / "1000g_panel_dosages.csv"
    unrel_path = raw_base / "1000g_2504_unrelated_samples.txt"
    ped_path = raw_base / "1000g_3202_samples_ped_population.txt"
    vcf_path = raw_base / "1000g_panel_snps.vcf"

    for req_path in (dosage_path, unrel_path, ped_path):
        if not req_path.is_file():
            raise FileNotFoundError(
                f"Required raw 1000G file not found: {req_path}. "
                "Run `python scripts/download_real_data.py` first."
            )

    dos_df = pd.read_csv(dosage_path)
    unrel_df = pd.read_csv(unrel_path, sep="\t")
    ped_df = pd.read_csv(ped_path, sep=r"\s+")

    unrel_ids = unrel_df["sample_id"].astype(str).str.strip().tolist()
    if len(unrel_ids) != 2504 or len(set(unrel_ids)) != 2504:
        raise ValueError(f"Expected 2,504 unique unrelated sample IDs in {unrel_path}, got {len(unrel_ids)}")

    real_df = dos_df[dos_df["sample"].astype(str).isin(set(unrel_ids))].copy()
    if len(real_df) != 2504 or real_df["sample"].nunique() != 2504:
        raise ValueError(f"Expected 2,504 matched unrelated rows in {dosage_path}, got {len(real_df)}")

    pop_map = dict(zip(ped_df["SampleID"].astype(str), ped_df["Superpopulation"].astype(str)))
    sex_map = {
        str(sid): ("M" if int(sx) == 1 else "F")
        for sid, sx in zip(ped_df["SampleID"], ped_df["Sex"])
    }
    real_df = real_df.rename(columns={"sample": "sample_id"}).drop(columns=["population"], errors="ignore")
    real_df["population"] = real_df["sample_id"].map(pop_map)
    real_df["sex"] = real_df["sample_id"].map(sex_map).fillna("F")

    pop_counts = real_df["population"].value_counts().to_dict()
    vcf_expected = _read_vcf_unrel_counts(vcf_path) or EXPECTED_1000G_UNREL_COUNTS
    if pop_counts != vcf_expected:
        raise ValueError(
            f"Unrelated super-population counts {pop_counts} do not match expected {vcf_expected}"
        )

    for rs in ("rs1427407", "rs766432", "rs9399137"):
        real_df[f"{rs}_protective_dosage"] = real_df[f"{rs}_dosage"].apply(
            lambda d, r=rs: protective_dosage(r, int(d))
        )

    real_df["hbb_diplotype"] = _infer_hbb_diplotype_series(
        real_df["rs334_dosage"], real_df["rs33930165_dosage"]
    )
    real_df["genotype_source"] = "1000G_real"
    real_df["sampling_weight"] = 1.0

    # Derive expected HW counts E_HW[SS], E_HW[SC] from the real 2,504 super-populations
    expected_ss = 0.0
    expected_sc = 0.0
    for pop_name, sub in real_df.groupby("population"):
        n_pop = len(sub)
        p_s = float(sub["rs334_dosage"].sum()) / (2.0 * n_pop)
        p_c = float(sub["rs33930165_dosage"].sum()) / (2.0 * n_pop)
        probs = _diplotype_probs(p_s, p_c)
        expected_ss += n_pop * probs["SS"]
        expected_sc += n_pop * probs["SC"]

    w_ss = expected_ss / HYBRID_ADDED_SS
    w_sc = expected_sc / HYBRID_ADDED_SC

    # Resample modifier genotypes ONLY from real AFR unrelated samples (N=661)
    afr_pool = real_df[real_df["population"] == "AFR"].reset_index(drop=True)
    if len(afr_pool) == 0:
        raise ValueError("No AFR samples found in real unrelated panel")

    mod_cols = [
        "rs1427407_dosage",
        "rs766432_dosage",
        "rs9399137_dosage",
        "rs1427407_protective_dosage",
        "rs766432_protective_dosage",
        "rs9399137_protective_dosage",
    ]

    def _build_resampled(n_add: int, diplotype: str, s_dos: int, c_dos: int, weight: float, prefix: str) -> pd.DataFrame:
        idx = rng.integers(0, len(afr_pool), size=n_add)
        block = afr_pool.iloc[idx][mod_cols].reset_index(drop=True)
        block["sample_id"] = [f"{prefix}-{i + 1:04d}" for i in range(n_add)]
        block["population"] = "AFR"
        block["sex"] = np.where(rng.random(n_add) < 0.5, "M", "F")
        block["rs334_dosage"] = s_dos
        block["rs33930165_dosage"] = c_dos
        block["hbb_diplotype"] = diplotype
        block["genotype_source"] = "1000G_real_modifiers_resampled"
        block["sampling_weight"] = float(weight)
        return block

    ss_block = _build_resampled(HYBRID_ADDED_SS, "SS", 2, 0, w_ss, "SYN-SS")
    sc_block = _build_resampled(HYBRID_ADDED_SC, "SC", 1, 1, w_sc, "SYN-SC")
    combined = pd.concat([real_df, ss_block, sc_block], ignore_index=True)

    # Assign beta-globin HbS haplotypes and ln(HbF) effects per population
    pop_objs = {p.name: p for p in POPULATIONS}
    hap_labels = np.full(len(combined), "NA", dtype=object)
    hap_effects = np.zeros(len(combined), dtype=float)
    for pop_name in combined["population"].unique():
        mask = (combined["population"] == pop_name).to_numpy()
        pop_prof = pop_objs[str(pop_name)]
        lab, eff = _assign_hbs_haplotypes(
            rng, pop_prof, combined.loc[mask, "rs334_dosage"].to_numpy(dtype=int)
        )
        hap_labels[mask] = lab
        hap_effects[mask] = eff
    combined["hbs_haplotype"] = hap_labels

    combined = _simulate_phenotypes(rng, combined, hap_effects)
    combined["phenotype_source"] = "modelled_from_GWAS_effects"

    order = [
        "sample_id", "population", "sex", "hbb_diplotype", "hbs_haplotype",
        "rs334_dosage", "rs33930165_dosage",
        "rs1427407_dosage", "rs766432_dosage", "rs9399137_dosage",
        "rs1427407_protective_dosage", "rs766432_protective_dosage", "rs9399137_protective_dosage",
        "HbF_pct", "Hb_gdl", "MCV_fl", "retic_pct",
        "severity_latent", "voc_per_year", "severity_class",
        "sampling_weight", "genotype_source", "phenotype_source",
    ]
    return combined[order].reset_index(drop=True)



def hwe_exact_pvalue(n_hom_ref: int, n_het: int, n_hom_alt: int) -> float:
    """Exact Hardy-Weinberg test (Wigginton, Cutler & Abecasis 2005).

    Args:
        n_hom_ref: Count of dosage-0 genotypes.
        n_het: Count of dosage-1 genotypes.
        n_hom_alt: Count of dosage-2 genotypes.

    Returns:
        Two-sided exact p-value in [0, 1].
    """
    n = n_hom_ref + n_het + n_hom_alt
    if n == 0:
        return 1.0
    hom_c, hom_r = max(n_hom_ref, n_hom_alt), min(n_hom_ref, n_hom_alt)
    rare = 2 * hom_r + n_het
    if rare == 0:
        return 1.0
    probs = [0.0] * (rare + 1)
    mid = int(rare * (2 * n - rare) / (2 * n))
    if (mid % 2) != (rare % 2):
        mid += 1
    probs[mid] = 1.0
    total = 1.0
    het, hr, hc = mid, (rare - mid) / 2.0, n - mid - (rare - mid) / 2.0
    while het >= 2:
        probs[het - 2] = probs[het] * het * (het - 1.0) / (4.0 * (hr + 1.0) * (hc + 1.0))
        total += probs[het - 2]
        het, hr, hc = het - 2, hr + 1, hc + 1
    het, hr, hc = mid, (rare - mid) / 2.0, n - mid - (rare - mid) / 2.0
    while het <= rare - 2:
        probs[het + 2] = probs[het] * 4.0 * hr * hc / ((het + 2.0) * (het + 1.0))
        total += probs[het + 2]
        het, hr, hc = het + 2, hr - 1, hc - 1
    probs = [p / total for p in probs]
    return float(min(1.0, sum(p for p in probs if p <= probs[n_het] + 1e-12)))


def validate_cohort(df: pd.DataFrame, mode: str = "enriched") -> dict[str, Any]:
    """Run biological sanity checks and return them as a JSON-serialisable dict.

    Checks: class balance, within-ancestry HWE of the modifier SNPs (and of HBB
    in ``population`` mode), LD (r^2) between the BCL11A SNPs, and the expected
    signs of key correlations among HbSS patients.
    """
    report: dict[str, Any] = {"n": int(len(df)), "mode": mode}
    report["class_counts"] = {int(k): int(v) for k, v in df["severity_class"].value_counts().sort_index().items()}
    report["diplotype_counts"] = {k: int(v) for k, v in df["hbb_diplotype"].value_counts().items()}
    report["population_counts"] = {k: int(v) for k, v in df["population"].value_counts().items()}

    hwe: dict[str, dict[str, float]] = {}
    for pop, sub in df.groupby("population"):
        row: dict[str, float] = {}
        snps = ["rs1427407_dosage", "rs766432_dosage", "rs9399137_dosage"]
        if mode == "population":
            snps += ["rs334_dosage", "rs33930165_dosage"]
        for col in snps:
            counts = sub[col].value_counts()
            row[col] = round(hwe_exact_pvalue(int(counts.get(0, 0)), int(counts.get(1, 0)), int(counts.get(2, 0))), 4)
        hwe[str(pop)] = row
    report["hwe_pvalues_within_population"] = hwe
    pvals = [p for row in hwe.values() for p in row.values()]
    report["hwe_min_pvalue"] = min(pvals) if pvals else None
    report["hwe_note"] = (
        "With ~15-25 tests, a few p<0.05 are expected by chance; flag p<0.001 as a defect."
    )

    afr = df[df["population"] == "AFR"]
    if len(afr) > 30:
        r = np.corrcoef(afr["rs1427407_protective_dosage"], afr["rs766432_protective_dosage"])[0, 1]
        report["ld_r2_bcl11a_pair_AFR"] = round(float(r**2), 3)

    ss = df[df["hbb_diplotype"] == "SS"]
    if len(ss) > 30:
        report["HbSS_correlations"] = {
            "HbF~rs1427407_protective": round(float(ss["HbF_pct"].corr(ss["rs1427407_protective_dosage"], method="spearman")), 3),
            "HbF~rs9399137_protective": round(float(ss["HbF_pct"].corr(ss["rs9399137_protective_dosage"], method="spearman")), 3),
            "HbF~VOC_per_year": round(float(ss["HbF_pct"].corr(ss["voc_per_year"], method="spearman")), 3),
            "HbF~severity_latent": round(float(ss["HbF_pct"].corr(ss["severity_latent"], method="spearman")), 3),
        }
        report["HbSS_class3_fraction"] = round(float((ss["severity_class"] == 3).mean()), 3)
        report["HbSS_HbF_median_by_rs1427407_protective"] = {
            int(k): round(float(v), 2) for k, v in ss.groupby("rs1427407_protective_dosage")["HbF_pct"].median().items()
        }
    sc = df[df["hbb_diplotype"] == "SC"]
    if len(sc) > 30:
        report["HbSC_class3_fraction"] = round(float((sc["severity_class"] == 3).mean()), 3)
    report["median_labs_by_diplotype"] = {
        d: {c: round(float(v), 2) for c, v in row.items()}
        for d, row in df.groupby("hbb_diplotype")[["HbF_pct", "Hb_gdl", "MCV_fl", "retic_pct"]].median().iterrows()
    }
    return report


# =========================================================================== #
# VCF generation
# =========================================================================== #
@dataclass(frozen=True)
class SiteCall:
    """One line of a generated VCF. ``gt``/``dp``/``gq`` may be ``None`` => missing."""

    rsid: str
    gt: str | None
    dp: int | None
    gq: int | None
    filter: str = "PASS"
    ref: str | None = None  # override REF (to simulate a mismatch)
    ad: str | None = None


@dataclass(frozen=True)
class PatientProfile:
    """A named test patient: genotypes (GT strings) and laboratory values."""

    key: str
    sample_id: str
    description: str
    genotypes: Mapping[str, str]
    expected_diplotype: str
    labs: Mapping[str, float] | None = None


PROFILES: tuple[PatientProfile, ...] = (
    PatientProfile(
        "normal_HbAA", "PT_NORMAL_AA", "Normal HbAA, no HbF-raising alleles",
        {"rs334": "0/0", "rs33930165": "0/0", "rs1427407": "1/1", "rs766432": "1/1", "rs9399137": "0/0"},
        "AA", {"HbF_pct": 0.4, "Hb_gdl": 14.1, "MCV_fl": 89.0, "retic_pct": 1.0},
    ),
    PatientProfile(
        "carrier_HbAS", "PT_CARRIER_AS", "Sickle cell trait (HbAS)",
        {"rs334": "0|1", "rs33930165": "0/0", "rs1427407": "1/1", "rs766432": "0/1", "rs9399137": "0/1"},
        "AS", {"HbF_pct": 0.8, "Hb_gdl": 13.4, "MCV_fl": 86.0, "retic_pct": 1.2},
    ),
    PatientProfile(
        "severe_HbSS_low_hbf", "PT_SEVERE_SS", "HbSS, no protective modifier alleles, low HbF",
        {"rs334": "1/1", "rs33930165": "0/0", "rs1427407": "1/1", "rs766432": "1/1", "rs9399137": "0/0"},
        "SS", {"HbF_pct": 3.2, "Hb_gdl": 7.2, "MCV_fl": 83.0, "retic_pct": 14.0},
    ),
    PatientProfile(
        "compensated_HbSS_protective", "PT_COMP_SS", "HbSS with protective BCL11A/HBS1L-MYB alleles",
        {"rs334": "1|1", "rs33930165": "0/0", "rs1427407": "0/0", "rs766432": "0/1", "rs9399137": "0/1"},
        "SS", {"HbF_pct": 21.0, "Hb_gdl": 9.6, "MCV_fl": 96.0, "retic_pct": 5.0},
    ),
    PatientProfile(
        "compound_HbSC", "PT_COMPOUND_SC", "Compound heterozygote HbSC",
        {"rs334": "0/1", "rs33930165": "0|1", "rs1427407": "0/1", "rs766432": "1/1", "rs9399137": "0/0"},
        "SC", {"HbF_pct": 2.1, "Hb_gdl": 10.9, "MCV_fl": 79.0, "retic_pct": 4.4},
    ),
    PatientProfile(
        "parent_mother_HbAS", "PARENT_MOTHER", "Carrier mother (HbAS), BCL11A heterozygote",
        {"rs334": "0/1", "rs33930165": "0/0", "rs1427407": "0/1", "rs766432": "0/1", "rs9399137": "0/0"},
        "AS", None,
    ),
    PatientProfile(
        "parent_father_HbAS", "PARENT_FATHER", "Carrier father (HbAS), HBS1L-MYB heterozygote",
        {"rs334": "0/1", "rs33930165": "0/0", "rs1427407": "1/1", "rs766432": "0/1", "rs9399137": "0/1"},
        "AS", None,
    ),
)


def _ad_string(rng: np.random.Generator, gt: str, dp: int) -> str:
    """Plausible allelic depths 'ref,alt' for a genotype and depth."""
    alleles = gt.replace("|", "/").split("/")
    n_alt = sum(a == "1" for a in alleles)
    if n_alt == 0:
        alt = int(rng.binomial(dp, 0.004))
    elif n_alt == 2:
        alt = dp - int(rng.binomial(dp, 0.004))
    else:
        alt = int(np.clip(rng.binomial(dp, 0.5), round(0.3 * dp), round(0.7 * dp)))
    return f"{dp - alt},{alt}"


def _profile_site_calls(rng: np.random.Generator, profile: PatientProfile) -> list[SiteCall]:
    calls: list[SiteCall] = []
    for spec in PANEL:
        gt = profile.genotypes[spec.rsid]
        dp = max(20, int(rng.poisson(38)))
        het = gt.replace("|", "/") in ("0/1", "1/0")
        gq = int(min(99, max(60, rng.normal(88, 8)))) if het else 99
        calls.append(SiteCall(spec.rsid, gt, dp, gq, "PASS", None, _ad_string(rng, gt, dp)))
    return calls


def render_vcf(sample_id: str, site_calls: Sequence[SiteCall], file_date: str | None = None) -> str:
    """Render a VCF v4.2 (GRCh38) document for one sample.

    Args:
        sample_id: Sample column name.
        site_calls: Sites to emit; panel variants not listed are omitted.
        file_date: ``YYYYMMDD``; defaults to today.

    Returns:
        VCF text (tab-delimited, newline-terminated).
    """
    file_date = file_date or date.today().strftime("%Y%m%d")
    header = [
        "##fileformat=VCFv4.2",
        f"##fileDate={file_date}",
        f"##source=sickle_cell_risk.data_generator v{GENERATOR_VERSION} (SYNTHETIC DATA - NOT A REAL PATIENT)",
        f"##reference={GENOME_BUILD}",
    ]
    header += [f"##contig=<ID={c},length={length},assembly={GENOME_BUILD}>" for c, length in CONTIG_LENGTHS.items()]
    header += [
        '##FILTER=<ID=PASS,Description="All filters passed">',
        '##FILTER=<ID=LowQual,Description="Low quality call">',
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total read depth">',
        '##INFO=<ID=GENE,Number=1,Type=String,Description="Gene symbol">',
        '##INFO=<ID=HGVSC,Number=1,Type=String,Description="HGVS coding change (HBB only)">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths (ref,alt)">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype quality">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + sample_id,
    ]
    chrom_rank = {c: i for i, c in enumerate(CONTIG_LENGTHS)}
    rows: list[tuple[int, int, str]] = []
    for sc in site_calls:
        spec = VARIANTS_BY_RSID[sc.rsid]
        info = [f"DP={sc.dp}" if sc.dp is not None else "DP=.", f"GENE={spec.gene}"]
        if spec.hgvs_c:
            info.append(f"HGVSC={spec.hgvs_c.replace('>', '_to_')}")
        qual = "." if sc.gq is None else str(min(2000, sc.gq * 12))
        sample = ":".join(
            [sc.gt or "./.", sc.ad or ".", "." if sc.dp is None else str(sc.dp), "." if sc.gq is None else str(sc.gq)]
        )
        line = "\t".join(
            [spec.vcf_chrom, str(spec.pos), spec.rsid, sc.ref or spec.ref, spec.alt, qual, sc.filter, ";".join(info),
             "GT:AD:DP:GQ", sample]
        )
        rows.append((chrom_rank[spec.vcf_chrom], spec.pos, line))
    rows.sort()
    return "\n".join(header + [r[2] for r in rows]) + "\n"


def qc_demo_vcf(file_date: str | None = None) -> str:
    """A deliberately defective VCF exercising the parser's QC flags.

    * rs334: ``FILTER=LowQual``, DP=6, GQ=12   -> FILTER_NOT_PASS, LOW_DP, LOW_GQ
    * rs33930165: ``./.`` with missing DP/GQ   -> MISSING_GT, DP_MISSING, GQ_MISSING
    * rs1427407: clean phased call             -> passes
    * rs766432: absent from file               -> NOT_IN_VCF
    * rs9399137: wrong REF base                -> REF_MISMATCH
    """
    calls = [
        SiteCall("rs334", "0/1", 6, 12, "LowQual", None, "3,3"),
        SiteCall("rs33930165", "./.", None, None, "PASS", None, None),
        SiteCall("rs1427407", "0|1", 41, 99, "PASS", None, "20,21"),
        SiteCall("rs9399137", "0/1", 35, 88, "PASS", "G", "17,18"),
    ]
    return render_vcf("PT_QC_DEMO", calls, file_date)


def write_vcf_set(out_dir: Path, seed: int = 42, file_date: str | None = None) -> list[Path]:
    """Write all patient/parent VCFs, the QC-demo VCF and ``patient_labs.json``.

    Returns:
        Paths of the written files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    written: list[Path] = []
    labs: dict[str, Any] = {}
    for profile in PROFILES:
        path = out_dir / f"{profile.key}.vcf"
        path.write_text(render_vcf(profile.sample_id, _profile_site_calls(rng, profile), file_date), encoding="utf-8")
        written.append(path)
        labs[profile.key] = {
            "sample_id": profile.sample_id,
            "description": profile.description,
            "expected_diplotype": profile.expected_diplotype,
            "labs": dict(profile.labs) if profile.labs else None,
        }
    qc_path = out_dir / "qc_failure_demo.vcf"
    qc_path.write_text(qc_demo_vcf(file_date), encoding="utf-8")
    written.append(qc_path)
    labs_path = out_dir / "patient_labs.json"
    labs_path.write_text(json.dumps({"_disclaimer": DISCLAIMER, "profiles": labs}, indent=2), encoding="utf-8")
    written.append(labs_path)
    return written


# =========================================================================== #
# CLI
# =========================================================================== #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate synthetic sickle-cell cohort and VCF test files.")
    p.add_argument("--n", type=int, default=4000, help="cohort size (default 4000)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=("enriched", "population"), default="enriched")
    p.add_argument("--cohort-dir", type=Path, default=COHORT_DIR)
    p.add_argument("--vcf-dir", type=Path, default=VCF_DIR)
    p.add_argument("--source", choices=("synthetic", "real_1000g"), default="synthetic", help="Data source: synthetic (default) or real 1000 Genomes panel")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.source == "real_1000g":
        try:
            df = generate_hybrid_cohort(args.n, args.seed)
        except (ValueError, FileNotFoundError) as exc:
            logger.error("%s", exc)
            return 2

        args.cohort_dir.mkdir(parents=True, exist_ok=True)
        csv_path = args.cohort_dir / "real_hybrid_cohort.csv"
        df.to_csv(csv_path, index=False)

        report = validate_cohort(df, mode="enriched")
        src_pop = df.groupby(["genotype_source", "population"]).size().unstack(fill_value=0)
        weighted_dip = (
            df.groupby("hbb_diplotype")["sampling_weight"].sum() / df["sampling_weight"].sum()
        ).to_dict()
        meta = {
            "generator_version": GENERATOR_VERSION,
            "source": "real_1000g",
            "seed": args.seed,
            "genome_build": GENOME_BUILD,
            "disclaimer": DISCLAIMER,
            "total_rows": int(len(df)),
            "unique_sample_ids": int(df["sample_id"].nunique()),
            "genotype_source_counts": {str(k): int(v) for k, v in df["genotype_source"].value_counts().items()},
            "genotype_source_by_population": {str(r): {str(c): int(v) for c, v in row.items()} for r, row in src_pop.iterrows()},
            "phenotype_source": "modelled_from_GWAS_effects",
            "weighted_diplotype_frequencies": {str(k): round(float(v), 6) for k, v in weighted_dip.items()},
            "validation": report,
        }
        meta_path = args.cohort_dir / "real_hybrid_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

        print(f"Hybrid cohort rows: {len(df)} (unique sample_id: {df['sample_id'].nunique()})")
        print("\n=== genotype_source x population ===")
        print(df.groupby(["genotype_source", "population"]).size().to_string())
        print("\n=== hbb_diplotype counts ===")
        print(df["hbb_diplotype"].value_counts().sort_index().to_string())
        print("\n=== sampling_weight by genotype_source ===")
        print(df.groupby("genotype_source")["sampling_weight"].describe().to_string())
        print(f"\nSaved: {csv_path}")
        print(f"Metadata: {meta_path}")
        logger.info("Class counts: %s", report["class_counts"])
        logger.info(DISCLAIMER)
        return 0

    try:
        df = generate_cohort(args.n, args.seed, args.mode)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    args.cohort_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.cohort_dir / "sickle_cohort.csv"
    df.to_csv(csv_path, index=False)

    report = validate_cohort(df, args.mode)
    meta = {
        "generator_version": GENERATOR_VERSION, "seed": args.seed, "mode": args.mode,
        "genome_build": GENOME_BUILD, "disclaimer": DISCLAIMER, "validation": report,
        "populations": [p.__dict__ | {"haplotype_probs": dict(p.haplotype_probs)} for p in POPULATIONS],
    }
    (args.cohort_dir / "cohort_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    vcfs = write_vcf_set(args.vcf_dir, args.seed)

    logger.info("Cohort: %d samples -> %s", len(df), csv_path)
    logger.info("Class counts: %s", report["class_counts"])
    logger.info("Wrote %d VCF/aux files to %s", len(vcfs), args.vcf_dir)
    logger.info(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
