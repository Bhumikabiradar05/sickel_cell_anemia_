"""Unit tests for the VCF parser, QC logic and Mendelian rule engine (Phase 1).

Phase 4 adds ``test_pipeline.py`` (API / model / end-to-end tests).
"""

from __future__ import annotations

import gzip
from fractions import Fraction
from pathlib import Path

import pytest

from src.data_generator import PROFILES, generate_cohort, hwe_exact_pvalue, qc_demo_vcf, render_vcf, SiteCall, write_vcf_set
from src.vcf_parser import (
    GenotypeConsistencyError, InsufficientDataError, QCFlag, QCThresholds,
    VCFError, VCFHeaderError, VCFRecordError, apply_guardrail, classify_acmg,
    compute_offspring_risk, genotype_to_dosage, hbb_diplotype, interpret_genotype,
    interpret_parsed, parse_genotype, parse_vcf, parse_vcf_bytes, parse_vcf_text,
)
from src.vcf_parser import offspring_hbb_distribution, offspring_modifier_distribution

HEADER = (
    "##fileformat=VCFv4.2\n##reference=GRCh38\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
)
RS334 = "chr11\t5227002\trs334\tT\tA\t500\tPASS\tDP=40\tGT:DP:GQ\t{}\n"


def vcf(*records: str, header: str = HEADER) -> str:
    return header + "".join(records)


# --------------------------------------------------------------------------- #
# Genotype -> dosage
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "gt,expected",
    [("0/0", 0), ("0|0", 0), ("0/1", 1), ("1/0", 1), ("0|1", 1), ("1|0", 1),
     ("1/1", 2), ("1|1", 2), ("./.", None), (".|.", None), ("./1", None), (".", None), ("1", None)],
)
def test_genotype_to_dosage(gt: str, expected: int | None) -> None:
    assert genotype_to_dosage(gt) == expected


@pytest.mark.parametrize("bad", ["", "a/b", "0/x", "0//1", "0/1/1", "/1", "0 1", "0/-1"])
def test_malformed_genotypes_raise(bad: str) -> None:
    with pytest.raises(VCFRecordError):
        parse_genotype(bad)


def test_phasing_detected() -> None:
    assert parse_genotype("0|1").phased is True
    assert parse_genotype("0/1").phased is False
    assert parse_genotype("./.").is_missing
    assert parse_genotype("./1").is_partially_missing


def test_alt_index_for_multiallelic() -> None:
    assert genotype_to_dosage("1/2", alt_index=2) == 1
    assert genotype_to_dosage("2/2", alt_index=2) == 2


# --------------------------------------------------------------------------- #
# Header validation
# --------------------------------------------------------------------------- #
def test_empty_file_rejected() -> None:
    with pytest.raises(VCFHeaderError):
        parse_vcf_text("")


def test_missing_fileformat_rejected() -> None:
    with pytest.raises(VCFHeaderError, match="fileformat"):
        parse_vcf_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")


def test_vcf_v3_rejected() -> None:
    with pytest.raises(VCFHeaderError):
        parse_vcf_text("##fileformat=VCFv3.3\n#CHROM\tPOS\n")


def test_missing_chrom_header_rejected() -> None:
    with pytest.raises(VCFHeaderError, match="CHROM"):
        parse_vcf_text("##fileformat=VCFv4.2\n##reference=GRCh38\n")


def test_space_delimited_header_rejected() -> None:
    with pytest.raises(VCFHeaderError, match="TAB"):
        parse_vcf_text("##fileformat=VCFv4.2\n#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT S1\n")


def test_wrong_column_names_rejected() -> None:
    with pytest.raises(VCFHeaderError):
        parse_vcf_text("##fileformat=VCFv4.2\n#CHROM\tPOSITION\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")


def test_no_sample_column_rejected() -> None:
    with pytest.raises(VCFHeaderError, match="sample"):
        parse_vcf_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")


def test_data_before_header_rejected() -> None:
    with pytest.raises(VCFHeaderError):
        parse_vcf_text("##fileformat=VCFv4.2\n" + RS334.format("0/1:40:99"))


def test_unknown_sample_requested() -> None:
    with pytest.raises(VCFError, match="not found"):
        parse_vcf_text(vcf(RS334.format("0/1:40:99")), sample_id="NOPE")


def test_binary_garbage_rejected() -> None:
    with pytest.raises(VCFError):
        parse_vcf_bytes(b"\xff\xfe\x00\x81garbage\x92")


def test_grch37_reference_warns() -> None:
    header = HEADER.replace("GRCh38", "GRCh37")
    parsed = parse_vcf_text(vcf(RS334.format("0/1:40:99"), header=header))
    assert any("GRCh37" in w for w in parsed.warnings)


# --------------------------------------------------------------------------- #
# QC
# --------------------------------------------------------------------------- #
def test_good_call_passes_and_gets_dosage() -> None:
    p = parse_vcf_text(vcf(RS334.format("0|1:40:99")))
    c = p.call("rs334")
    assert c.qc_pass and c.dosage == 1 and c.usable_dosage == 1 and c.phased is True
    assert c.dp == 40 and c.gq == 99


def test_filter_not_pass_fails() -> None:
    rec = RS334.replace("\tPASS\t", "\tLowQual\t").format("0/1:40:99")
    c = parse_vcf_text(vcf(rec)).call("rs334")
    assert QCFlag.FILTER_NOT_PASS in c.flags and not c.qc_pass
    assert c.dosage == 1 and c.usable_dosage is None  # parsed but unusable


def test_filter_unset_policy() -> None:
    rec = RS334.replace("\tPASS\t", "\t.\t").format("0/1:40:99")
    assert QCFlag.FILTER_UNSET in parse_vcf_text(vcf(rec)).call("rs334").flags
    lenient = parse_vcf_text(vcf(rec), thresholds=QCThresholds(allow_unset_filter=True))
    assert lenient.call("rs334").qc_pass


@pytest.mark.parametrize("sample,flag", [("0/1:5:99", QCFlag.LOW_DP), ("0/1:40:10", QCFlag.LOW_GQ)])
def test_low_depth_or_quality(sample: str, flag: QCFlag) -> None:
    c = parse_vcf_text(vcf(RS334.format(sample))).call("rs334")
    assert flag in c.flags and c.usable_dosage is None


def test_thresholds_are_configurable() -> None:
    p = parse_vcf_text(vcf(RS334.format("0/1:5:10")), thresholds=QCThresholds(min_dp=1, min_gq=1))
    assert p.call("rs334").qc_pass


def test_missing_dp_gq_flagged_unless_disabled() -> None:
    rec = "chr11\t5227002\trs334\tT\tA\t.\tPASS\t.\tGT\t0/1\n"
    c = parse_vcf_text(vcf(rec)).call("rs334")
    assert QCFlag.DP_MISSING in c.flags and QCFlag.GQ_MISSING in c.flags
    ok = parse_vcf_text(vcf(rec), thresholds=QCThresholds(min_dp=None, min_gq=None))
    assert ok.call("rs334").usable_dosage == 1


def test_dp_falls_back_to_info() -> None:
    rec = "chr11\t5227002\trs334\tT\tA\t.\tPASS\tDP=33\tGT:GQ\t0/1:90\n"
    assert parse_vcf_text(vcf(rec)).call("rs334").dp == 33


@pytest.mark.parametrize("gt,flag", [("./.", QCFlag.MISSING_GT), ("./1", QCFlag.PARTIAL_MISSING_GT),
                                     ("0/x", QCFlag.MALFORMED_GT), ("1", QCFlag.HAPLOID_GT)])
def test_bad_genotypes_become_flags(gt: str, flag: QCFlag) -> None:
    c = parse_vcf_text(vcf(RS334.format(f"{gt}:40:99"))).call("rs334")
    assert flag in c.flags and c.dosage is None and c.usable_dosage is None


def test_strict_mode_raises_on_malformed_gt() -> None:
    with pytest.raises(VCFRecordError):
        parse_vcf_text(vcf(RS334.format("0/x:40:99")), strict=True)


def test_ref_mismatch_flagged() -> None:
    rec = RS334.replace("\tT\tA\t", "\tG\tA\t").format("0/1:40:99")
    assert QCFlag.REF_MISMATCH in parse_vcf_text(vcf(rec)).call("rs334").flags


def test_wrong_alt_allele_flagged_unexpected() -> None:
    rec = RS334.replace("\tT\tA\t", "\tT\tG\t").format("1/1:40:99")
    c = parse_vcf_text(vcf(rec)).call("rs334")
    assert QCFlag.UNEXPECTED_ALLELE in c.flags and c.usable_dosage is None


def test_multiallelic_site_resolved() -> None:
    rec = RS334.replace("\tT\tA\t", "\tT\tG,A\t").format("2/2:40:99")
    assert parse_vcf_text(vcf(rec)).call("rs334").usable_dosage == 2
    rec2 = RS334.replace("\tT\tA\t", "\tT\tG,A\t").format("1/2:40:99")
    assert QCFlag.UNEXPECTED_ALLELE in parse_vcf_text(vcf(rec2)).call("rs334").flags


def test_gt_index_beyond_alt_list_is_malformed() -> None:
    c = parse_vcf_text(vcf(RS334.format("0/3:40:99"))).call("rs334")
    assert QCFlag.MALFORMED_GT in c.flags


def test_absent_locus_is_unknown_not_reference() -> None:
    p = parse_vcf_text(vcf(RS334.format("0/1:40:99")))
    c = p.call("rs33930165")
    assert QCFlag.NOT_IN_VCF in c.flags and c.usable_dosage is None and not p.is_hbb_usable
    assumed = parse_vcf_text(vcf(RS334.format("0/1:40:99")), assume_ref_if_absent=True)
    assert assumed.call("rs33930165").usable_dosage == 0 and assumed.is_hbb_usable


def test_position_fallback_and_mismatch_warning() -> None:
    by_pos = RS334.replace("\trs334\t", "\t.\t").format("0/1:40:99")
    assert parse_vcf_text(vcf(by_pos)).call("rs334").usable_dosage == 1
    moved = RS334.replace("\t5227002\t", "\t5000000\t").format("0/1:40:99")
    c = parse_vcf_text(vcf(moved)).call("rs334")
    assert QCFlag.POSITION_MISMATCH in c.flags and c.qc_pass  # warning only


def test_chr_prefix_optional() -> None:
    rec = RS334.replace("chr11", "11").format("0/1:40:99")
    assert parse_vcf_text(vcf(rec)).call("rs334").usable_dosage == 1


def test_non_panel_records_ignored_and_bad_pos_skipped() -> None:
    other = "chr1\t100\trs999\tA\tG\t50\tPASS\tDP=30\tGT:DP:GQ\t0/1:30:90\n"
    bad = "chr11\tNOTANINT\trsX\tA\tG\t50\tPASS\t.\tGT\t0/1\n"
    p = parse_vcf_text(vcf(other, bad, RS334.format("0/1:40:99")))
    assert p.n_records_ignored == 2 and p.call("rs334").usable_dosage == 1
    assert any("POS" in w for w in p.warnings)
    with pytest.raises(VCFRecordError):
        parse_vcf_text(vcf(bad), strict=True)


def test_duplicate_record_first_kept() -> None:
    p = parse_vcf_text(vcf(RS334.format("0/1:40:99"), RS334.format("1/1:40:99")))
    assert p.call("rs334").dosage == 1 and any("duplicate" in w for w in p.warnings)


def test_truncated_record_flagged() -> None:
    rec = "chr11\t5227002\trs334\tT\tA\t500\tPASS\tDP=40\n"
    assert QCFlag.MALFORMED_RECORD in parse_vcf_text(vcf(rec)).call("rs334").flags


def test_multisample_selection() -> None:
    header = HEADER.replace("S1\n", "S1\tS2\n")
    rec = "chr11\t5227002\trs334\tT\tA\t500\tPASS\tDP=40\tGT:DP:GQ\t0/0:40:99\t1/1:40:99\n"
    first = parse_vcf_text(vcf(rec, header=header))
    assert first.sample_id == "S1" and first.call("rs334").dosage == 0
    assert any("Multi-sample" in w for w in first.warnings)
    assert parse_vcf_text(vcf(rec, header=header), sample_id="S2").call("rs334").dosage == 2


def test_gzip_bytes_and_file_roundtrip(tmp_path: Path) -> None:
    text = vcf(RS334.format("0/1:40:99"))
    assert parse_vcf_bytes(gzip.compress(text.encode())).call("rs334").dosage == 1
    plain, gz = tmp_path / "a.vcf", tmp_path / "a.vcf.gz"
    plain.write_text(text)
    gz.write_bytes(gzip.compress(text.encode()))
    assert parse_vcf(plain).call("rs334").dosage == 1
    assert parse_vcf(gz).call("rs334").dosage == 1
    with pytest.raises(FileNotFoundError):
        parse_vcf(tmp_path / "missing.vcf")


def test_crlf_line_endings() -> None:
    p = parse_vcf_text(vcf(RS334.format("0/1:40:99")).replace("\n", "\r\n"))
    assert p.call("rs334").usable_dosage == 1


def test_threshold_validation() -> None:
    with pytest.raises(ValueError):
        QCThresholds(min_dp=-1)


# --------------------------------------------------------------------------- #
# Generated files round-trip through the parser
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def vcf_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("vcf")
    write_vcf_set(out, seed=7, file_date="20260101")
    return out


@pytest.mark.parametrize("profile", PROFILES, ids=lambda p: p.key)
def test_generated_profiles_parse_to_expected_diplotype(profile, vcf_dir: Path) -> None:
    parsed = parse_vcf(vcf_dir / f"{profile.key}.vcf")
    assert parsed.file_format == "VCFv4.2" and parsed.reference == "GRCh38"
    assert parsed.all_loci_usable, parsed.qc_summary()
    interp = interpret_parsed(parsed)
    assert interp.diplotype == profile.expected_diplotype
    assert not parsed.warnings


def test_qc_demo_file_flags(vcf_dir: Path) -> None:
    p = parse_vcf(vcf_dir / "qc_failure_demo.vcf")
    flags = {r: {f for f in c.flags} for r, c in p.calls.items()}
    assert {QCFlag.FILTER_NOT_PASS, QCFlag.LOW_DP, QCFlag.LOW_GQ} <= flags["rs334"]
    assert QCFlag.MISSING_GT in flags["rs33930165"]
    assert p.call("rs1427407").usable_dosage == 1
    assert QCFlag.NOT_IN_VCF in flags["rs766432"]
    assert QCFlag.REF_MISMATCH in flags["rs9399137"]
    assert not p.is_hbb_usable
    assert interpret_parsed(p).interpretable is False


def test_render_vcf_is_deterministic_and_sorted() -> None:
    calls = [SiteCall("rs9399137", "0/1", 30, 90), SiteCall("rs334", "1/1", 30, 99)]
    a, b = render_vcf("X", calls, "20260101"), render_vcf("X", calls, "20260101")
    assert a == b
    body = [l.split("\t")[0] for l in a.splitlines() if not l.startswith("#")]
    assert body == ["chr6", "chr11"]


# --------------------------------------------------------------------------- #
# HBB diplotype + interpretation + guardrail
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("s,c,dip", [(0, 0, "AA"), (1, 0, "AS"), (0, 1, "AC"), (2, 0, "SS"),
                                     (1, 1, "SC"), (0, 2, "CC")])
def test_hbb_diplotype(s: int, c: int, dip: str) -> None:
    assert hbb_diplotype(s, c) == dip


def test_hbb_diplotype_unknown_and_impossible() -> None:
    assert hbb_diplotype(None, 0) is None
    for s, c in [(2, 1), (3, 0), (-1, 0), (1, 2)]:
        with pytest.raises(GenotypeConsistencyError):
            hbb_diplotype(s, c)


def _dos(s=0, c=0, a=0, b=0, m=0) -> dict[str, int | None]:
    return {"rs334": s, "rs33930165": c, "rs1427407": a, "rs766432": b, "rs9399137": m}


def test_interpretation_trait_and_disease() -> None:
    trait = interpret_genotype(_dos(s=1))
    assert trait.status == "Carrier" and trait.expected_class_range == (1, 1)
    assert trait.modifiers.tier == "not_applicable"
    ss = interpret_genotype(_dos(s=2))
    assert ss.status == "Affected" and ss.expected_class_range == (2, 3)
    assert all(v.acmg_class == "Pathogenic" for v in ss.variants)
    assert "recessive" in ss.inheritance


def test_modifier_tiers() -> None:
    # rs1427407 & rs766432: REF is HbF-raising (alt_dosage=2 -> protective=0).
    # rs9399137: ALT is HbF-raising (alt_dosage=0 -> protective=0).
    assert interpret_genotype(_dos(s=2, a=2, b=2, m=0)).modifiers.tier == "unfavourable"
    assert interpret_genotype(_dos(s=2, a=1, b=2, m=0)).modifiers.tier == "intermediate"
    assert interpret_genotype(_dos(s=2, a=0, b=1, m=1)).modifiers.tier == "favourable"
    unknown = interpret_genotype({**_dos(s=2), "rs9399137": None})
    assert unknown.modifiers.tier == "indeterminate" and unknown.issues


def test_protective_dosage_orientation_and_profiles(vcf_dir: Path) -> None:
    # (a) GT 0/0 at rs1427407 gives raw ALT dosage 0 and protective dosage 2
    from src.config import protective_dosage
    assert protective_dosage("rs1427407", 0) == 2
    assert protective_dosage("rs1427407", 2) == 0
    assert protective_dosage("rs766432", 0) == 2
    assert protective_dosage("rs9399137", 0) == 0
    assert protective_dosage("rs9399137", 2) == 2

    # (b) Regenerated compensated profile is "favourable", severe profile is "unfavourable"
    comp = parse_vcf(vcf_dir / "compensated_HbSS_protective.vcf")
    assert comp.dosages()["rs1427407"] == 0  # GT 0/0 (T/T)
    assert comp.protective_dosages()["rs1427407"] == 2
    assert interpret_parsed(comp).modifiers.tier == "favourable"

    sev = parse_vcf(vcf_dir / "severe_HbSS_low_hbf.vcf")
    assert sev.dosages()["rs1427407"] == 2  # GT 1/1 (G/G)
    assert sev.protective_dosages()["rs1427407"] == 0
    assert interpret_parsed(sev).modifiers.tier == "unfavourable"


def test_interpretation_with_unknown_hbb() -> None:
    interp = interpret_genotype({**_dos(), "rs334": None})
    assert not interp.interpretable and interp.diplotype is None and interp.issues
    assert "disclaimer" in interp.to_dict() and "PROTOTYPE" in interp.to_dict()["disclaimer"]


@pytest.mark.parametrize("dos,ml,final,overridden", [
    (_dos(), 0, 0, False), (_dos(), 3, 0, True),
    (_dos(s=1), 0, 1, True), (_dos(s=1), 3, 1, True), (_dos(s=1), 1, 1, False),
    (_dos(s=2), 0, 2, True), (_dos(s=2), 1, 2, True), (_dos(s=2), 3, 3, False), (_dos(s=2), 2, 2, False),
    (_dos(s=1, c=1), 3, 3, False), (_dos(c=2), 3, 2, True),
])
def test_guardrail_clamps_ml_output(dos, ml, final, overridden) -> None:
    r = apply_guardrail(ml, interpret_genotype(dos))
    assert (r.final_class, r.overridden, r.withheld) == (final, overridden, False)


def test_guardrail_withholds_when_hbb_unknown() -> None:
    r = apply_guardrail(3, interpret_genotype({**_dos(), "rs334": None}))
    assert r.withheld and r.final_class is None
    with pytest.raises(ValueError):
        apply_guardrail(7, interpret_genotype(_dos()))


# --------------------------------------------------------------------------- #
# ACMG combining rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("codes,expected", [
    (["PVS1", "PS1"], "Pathogenic"), (["PS3", "PS4"], "Pathogenic"), (["PS3", "PS4", "PP4"], "Pathogenic"),
    (["PS1", "PM1", "PM2"], "Likely pathogenic"), (["PM1", "PM2", "PM3"], "Likely pathogenic"),
    (["PS1", "PP1", "PP2"], "Likely pathogenic"), (["PVS1", "PM2"], "Likely pathogenic"),
    (["BA1"], "Benign"), (["BS1", "BS2"], "Benign"), (["BS1", "BP4"], "Likely benign"),
    (["BP1", "BP4"], "Likely benign"), (["PM2"], "Uncertain significance"), ([], "Uncertain significance"),
    (["PS3", "PS4", "BA1"], "Uncertain significance"), (["ps3", "PS3"], "Uncertain significance"),
])
def test_classify_acmg(codes, expected) -> None:
    assert classify_acmg(codes) == expected


def test_classify_acmg_rejects_unknown_code() -> None:
    with pytest.raises(ValueError):
        classify_acmg(["XX9"])


# --------------------------------------------------------------------------- #
# Mendelian offspring calculator
# --------------------------------------------------------------------------- #
def test_as_x_as_is_quarter_half_quarter() -> None:
    d = offspring_hbb_distribution("AS", "AS")
    assert d["AA"] == Fraction(1, 4) and d["AS"] == Fraction(1, 2) and d["SS"] == Fraction(1, 4)
    assert sum(d.values()) == 1


@pytest.mark.parametrize("p1,p2,expected", [
    ("AA", "AA", {"AA": 1}), ("AA", "SS", {"AS": 1}), ("SS", "SS", {"SS": 1}),
    ("AS", "SS", {"AS": Fraction(1, 2), "SS": Fraction(1, 2)}),
    ("AS", "AC", {"AA": Fraction(1, 4), "AS": Fraction(1, 4), "AC": Fraction(1, 4), "SC": Fraction(1, 4)}),
    ("SC", "AA", {"AS": Fraction(1, 2), "AC": Fraction(1, 2)}),
    ("SC", "SC", {"SS": Fraction(1, 4), "SC": Fraction(1, 2), "CC": Fraction(1, 4)}),
])
def test_offspring_distributions(p1, p2, expected) -> None:
    d = offspring_hbb_distribution(p1, p2)
    assert {k: v for k, v in d.items() if v} == {k: Fraction(v) for k, v in expected.items()}


def test_offspring_distribution_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        offspring_hbb_distribution("AA", "XX")


def test_modifier_distribution() -> None:
    het = offspring_modifier_distribution(1, 1)
    assert het == {0: Fraction(1, 4), 1: Fraction(1, 2), 2: Fraction(1, 4)}
    assert offspring_modifier_distribution(2, 0) == {0: 0, 1: 1, 2: 0}
    with pytest.raises(ValueError):
        offspring_modifier_distribution(3, 0)


def test_compute_offspring_risk_carrier_couple() -> None:
    r = compute_offspring_risk(_dos(s=1, a=1, b=1), _dos(s=1, b=1, m=1))
    assert r.p_sickle_cell_disease == pytest.approx(0.25) and r.p_hbss == pytest.approx(0.25)
    assert r.p_carrier == pytest.approx(0.5) and r.p_unaffected == pytest.approx(0.25)
    assert r.hbb_distribution_fractions["SS"] == "1/4"
    assert "25% HbSS" in r.summary
    assert r.modifier_distributions is not None and r.p_favourable_modifier_profile is not None
    assert 0.0 <= r.p_favourable_modifier_profile <= 1.0
    assert sum(r.hbb_distribution.values()) == pytest.approx(1.0)


def test_favourable_profile_extremes() -> None:
    # (c) Offspring modifier probabilities use protective dosage:
    # alt_dosage=0 at rs1427407 & rs766432 + alt_dosage=2 at rs9399137 -> max protective (2,2,2)
    best = compute_offspring_risk(_dos(s=1, a=0, b=0, m=2), _dos(s=1, a=0, b=0, m=2))
    assert best.p_favourable_modifier_profile == pytest.approx(1.0)
    assert best.modifier_distributions is not None
    assert best.modifier_distributions["rs1427407"][2] == pytest.approx(1.0)
    # alt_dosage=2 at rs1427407 & rs766432 + alt_dosage=0 at rs9399137 -> zero protective (0,0,0)
    worst = compute_offspring_risk(_dos(s=1, a=2, b=2, m=0), _dos(s=1, a=2, b=2, m=0))
    assert worst.p_favourable_modifier_profile == pytest.approx(0.0)
    assert worst.modifier_distributions is not None
    assert worst.modifier_distributions["rs1427407"][0] == pytest.approx(1.0)


def test_offspring_requires_known_hbb_and_skips_unknown_modifiers() -> None:
    with pytest.raises(InsufficientDataError):
        compute_offspring_risk({**_dos(s=1), "rs33930165": None}, _dos(s=1))
    r = compute_offspring_risk({**_dos(s=1), "rs766432": None}, _dos(s=1))
    assert r.modifier_distributions is None and r.p_favourable_modifier_profile is None
    assert r.p_sickle_cell_disease == pytest.approx(0.25)


def test_offspring_from_generated_parent_files(vcf_dir: Path) -> None:
    mom = parse_vcf(vcf_dir / "parent_mother_HbAS.vcf").dosages()
    dad = parse_vcf(vcf_dir / "parent_father_HbAS.vcf").dosages()
    r = compute_offspring_risk(mom, dad)
    assert (r.parent1_diplotype, r.parent2_diplotype) == ("AS", "AS")
    assert r.p_sickle_cell_disease == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# Cohort generator
# --------------------------------------------------------------------------- #
def test_hwe_exact_known_values() -> None:
    assert hwe_exact_pvalue(25, 50, 25) == pytest.approx(1.0, abs=1e-6)
    assert hwe_exact_pvalue(50, 0, 50) < 1e-6  # no hets at p=0.5: gross deviation
    assert hwe_exact_pvalue(100, 0, 0) == 1.0


def test_cohort_properties_and_reproducibility() -> None:
    a, b = generate_cohort(1200, seed=3), generate_cohort(1200, seed=3)
    assert a.equals(b)
    assert (generate_cohort(1200, seed=4)["HbF_pct"] != a["HbF_pct"]).any()
    assert a.isna().drop(columns="severity_latent").sum().sum() == 0
    assert set(a["severity_class"]) == {0, 1, 2, 3}
    assert ((a["rs334_dosage"] + a["rs33930165_dosage"]) <= 2).all()
    assert a["HbF_pct"].between(0.1, 40).all() and a["Hb_gdl"].between(4.5, 18.5).all()
    for dip, cls in (("AA", {0}), ("AS", {1}), ("AC", {1}), ("CC", {2})):
        assert set(a.loc[a["hbb_diplotype"] == dip, "severity_class"]) == cls
    assert set(a.loc[a["hbb_diplotype"].isin(["SS", "SC"]), "severity_class"]) <= {2, 3}
    ss = a[a["hbb_diplotype"] == "SS"]
    assert ss["HbF_pct"].corr(ss["rs1427407_protective_dosage"], method="spearman") > 0.1
    assert ss["HbF_pct"].corr(ss["rs1427407_dosage"], method="spearman") < -0.1
    assert ss["HbF_pct"].corr(ss["voc_per_year"], method="spearman") < 0


def test_population_mode_follows_hardy_weinberg_and_is_rarely_ss() -> None:
    df = generate_cohort(6000, seed=11, mode="population")
    assert (df["hbb_diplotype"] == "SS").mean() < 0.02
    assert (df["sampling_weight"] == 1).all()
    with pytest.raises(ValueError):
        generate_cohort(50)
    with pytest.raises(ValueError):
        generate_cohort(500, mode="bogus")
