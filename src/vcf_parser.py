"""VCF ingestion, quality control, and the ACMG-aligned Mendelian rule engine.

Two responsibilities live here:

1. **Bioinformatics ingestion + QC** - parse a VCF (v4.x), locate the sickle-cell
   panel variants (rsID-first, coordinate fallback), apply ``FILTER``/``DP``/``GQ``
   quality control and convert genotype strings (``0/0``, ``0|1``, ``1/1``,
   ``./.``) to ALT-allele dosages (``0``, ``1``, ``2``).
2. **Deterministic clinical guardrail** - an ACMG/AMP-aligned rule engine that
   (a) interprets the HBB diplotype (HbAA/AS/AC/SS/SC/CC), (b) combines ACMG
   evidence codes with the Richards et al. 2015 rules, (c) computes exact
   Mendelian offspring risks for a parental pair, and (d) constrains ML output
   so that a model can never contradict Mendelian genetics.

Design principle: *a locus that fails QC is "unknown", never silently "reference".*

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.** Not a medical device.
"""

from __future__ import annotations

import gzip
import itertools
import logging
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .config import (
    CURATED_ACMG_EVIDENCE,
    DEFAULT_MIN_DP,
    DEFAULT_MIN_GQ,
    DISCLAIMER,
    HBB_RSIDS,
    MODIFIER_LOG_HBF_EFFECT,
    MODIFIER_RSIDS,
    MODIFIER_TIER_CUTOFFS,
    PANEL,
    VARIANTS_BY_RSID,
    VariantSpec,
    protective_dosage,
)

logger = logging.getLogger(__name__)

__all__ = [
    "VCFError", "VCFHeaderError", "VCFRecordError", "GenotypeConsistencyError",
    "InsufficientDataError", "QCFlag", "QCThresholds", "ParsedGenotype",
    "GenotypeCall", "ParsedVCF", "parse_genotype", "genotype_to_dosage",
    "parse_vcf", "parse_vcf_text", "parse_vcf_bytes", "parse_vcf_lines",
    "hbb_diplotype", "classify_acmg", "interpret_genotype", "interpret_parsed",
    "apply_guardrail", "compute_offspring_risk", "ClinicalInterpretation",
    "GuardrailResult", "OffspringRisk",
]


# =========================================================================== #
# Exceptions
# =========================================================================== #
class VCFError(Exception):
    """Base class for every error raised by this module."""


class VCFHeaderError(VCFError):
    """The VCF header is missing, malformed, or unsupported."""


class VCFRecordError(VCFError):
    """A data record (or genotype string) is malformed."""


class GenotypeConsistencyError(VCFError):
    """Dosages are biologically impossible (e.g. S + C alleles > 2)."""


class InsufficientDataError(VCFError):
    """Required loci are missing/failed QC, so a result cannot be computed."""


# =========================================================================== #
# QC configuration and flags
# =========================================================================== #
class QCFlag(str, Enum):
    """Reasons a genotype call may be flagged. See :data:`FATAL_FLAGS`."""

    NOT_IN_VCF = "NOT_IN_VCF"
    FILTER_NOT_PASS = "FILTER_NOT_PASS"
    FILTER_UNSET = "FILTER_UNSET"
    LOW_DP = "LOW_DP"
    LOW_GQ = "LOW_GQ"
    DP_MISSING = "DP_MISSING"
    GQ_MISSING = "GQ_MISSING"
    MISSING_GT = "MISSING_GT"
    PARTIAL_MISSING_GT = "PARTIAL_MISSING_GT"
    MALFORMED_GT = "MALFORMED_GT"
    MALFORMED_RECORD = "MALFORMED_RECORD"
    HAPLOID_GT = "HAPLOID_GT"
    REF_MISMATCH = "REF_MISMATCH"
    UNEXPECTED_ALLELE = "UNEXPECTED_ALLELE"
    # --- non-fatal (warning only) ---
    POSITION_MISMATCH = "POSITION_MISMATCH"
    ASSUMED_REF = "ASSUMED_REF"


#: Flags that make a call unusable. Warning-only flags are excluded.
FATAL_FLAGS: frozenset[QCFlag] = frozenset(QCFlag) - {
    QCFlag.POSITION_MISMATCH,
    QCFlag.ASSUMED_REF,
}


@dataclass(frozen=True)
class QCThresholds:
    """Quality-control thresholds applied to every panel genotype.

    Attributes:
        min_dp: Minimum read depth; ``None`` disables the check. A missing DP
            fails when a threshold is set.
        min_gq: Minimum genotype quality; ``None`` disables the check.
        require_filter_pass: Require ``FILTER == PASS``.
        allow_unset_filter: Treat ``FILTER == "."`` (filters not applied) as OK.
    """

    min_dp: int | None = DEFAULT_MIN_DP
    min_gq: int | None = DEFAULT_MIN_GQ
    require_filter_pass: bool = True
    allow_unset_filter: bool = False

    def __post_init__(self) -> None:
        for name in ("min_dp", "min_gq"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0 or None, got {value}")


# =========================================================================== #
# Genotype string handling
# =========================================================================== #
_GT_RE = re.compile(r"^(?:\.|\d+)(?:[/|](?:\.|\d+))*$")
_SEP_RE = re.compile(r"[/|]")


@dataclass(frozen=True)
class ParsedGenotype:
    """A genotype string decomposed into allele indices.

    ``None`` in :attr:`alleles` denotes a missing allele (``.``).
    """

    alleles: tuple[int | None, ...]
    phased: bool

    @property
    def ploidy(self) -> int:
        return len(self.alleles)

    @property
    def is_missing(self) -> bool:
        """True if every allele is missing (``./.``, ``.|.``, ``.``)."""
        return all(a is None for a in self.alleles)

    @property
    def is_partially_missing(self) -> bool:
        """True for calls like ``./1`` where only some alleles are missing."""
        return any(a is None for a in self.alleles) and not self.is_missing


def parse_genotype(gt: str) -> ParsedGenotype:
    """Parse a VCF ``GT`` string.

    Args:
        gt: e.g. ``"0/1"``, ``"1|1"``, ``"./."``, ``"."``.

    Returns:
        The decomposed genotype. ``phased`` is True only if every separator is ``|``
        (a haploid call has no separator and is reported unphased).

    Raises:
        VCFRecordError: If the string is malformed or has ploidy > 2.
    """
    token = gt.strip() if isinstance(gt, str) else ""
    if not _GT_RE.match(token):
        raise VCFRecordError(f"Malformed GT field: {gt!r}")
    separators = _SEP_RE.findall(token)
    phased = bool(separators) and all(s == "|" for s in separators)
    alleles = tuple(None if a == "." else int(a) for a in _SEP_RE.split(token))
    if len(alleles) > 2:
        raise VCFRecordError(f"Unsupported ploidy {len(alleles)} in GT {gt!r}")
    return ParsedGenotype(alleles=alleles, phased=phased)


def genotype_to_dosage(gt: str, alt_index: int = 1) -> int | None:
    """Convert a genotype string into the dosage of one ALT allele.

    ``0/0 -> 0``, ``0/1`` or ``0|1`` or ``1|0 -> 1``, ``1/1 -> 2``. Any missing
    allele (``./.``, ``./1``) or non-diploid call returns ``None``.

    Args:
        gt: VCF genotype string.
        alt_index: 1-based index of the ALT allele to count (default first ALT).

    Raises:
        VCFRecordError: If ``gt`` is malformed.
    """
    parsed = parse_genotype(gt)
    if parsed.ploidy != 2 or any(a is None for a in parsed.alleles):
        return None
    return sum(1 for a in parsed.alleles if a == alt_index)


# =========================================================================== #
# Result containers
# =========================================================================== #
@dataclass
class GenotypeCall:
    """The QC-annotated genotype of one panel variant for one sample."""

    rsid: str
    gene: str
    chrom: str
    pos: int | None
    ref: str | None
    alt: str | None
    genotype: str | None = None
    phased: bool | None = None
    dosage: int | None = None
    dp: int | None = None
    gq: int | None = None
    filter: str | None = None
    flags: list[QCFlag] = field(default_factory=list)
    in_vcf: bool = True

    @property
    def qc_pass(self) -> bool:
        """True if no fatal QC flag is present."""
        return not any(f in FATAL_FLAGS for f in self.flags)

    @property
    def usable_dosage(self) -> int | None:
        """Dosage if the call passed QC, otherwise ``None``. Downstream code
        should use this, never :attr:`dosage` directly."""
        return self.dosage if self.qc_pass else None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return {
            "rsid": self.rsid, "gene": self.gene, "chrom": self.chrom,
            "pos": self.pos, "ref": self.ref, "alt": self.alt,
            "genotype": self.genotype, "phased": self.phased,
            "dosage": self.dosage, "usable_dosage": self.usable_dosage,
            "dp": self.dp, "gq": self.gq, "filter": self.filter,
            "qc_pass": self.qc_pass, "in_vcf": self.in_vcf,
            "flags": [f.value for f in self.flags],
        }


@dataclass
class ParsedVCF:
    """All panel genotypes of one sample plus file-level metadata."""

    sample_id: str
    source: str
    file_format: str
    reference: str | None
    calls: dict[str, GenotypeCall]
    warnings: list[str] = field(default_factory=list)
    n_records_read: int = 0
    n_records_ignored: int = 0
    thresholds: QCThresholds = field(default_factory=QCThresholds)

    def call(self, rsid: str) -> GenotypeCall:
        """Return the call for ``rsid`` (KeyError if not a panel variant)."""
        return self.calls[rsid]

    def dosages(self, usable_only: bool = True) -> dict[str, int | None]:
        """Map rsID -> ALT-allele dosage. With ``usable_only`` (default) QC failures are ``None``."""
        return {
            rsid: (c.usable_dosage if usable_only else c.dosage)
            for rsid, c in self.calls.items()
        }

    def protective_dosages(self, usable_only: bool = True) -> dict[str, int | None]:
        """Map modifier rsID -> HbF-raising (protective) allele dosage (0-2 or None)."""
        raw = self.dosages(usable_only=usable_only)
        return {r: protective_dosage(r, raw.get(r)) for r in MODIFIER_RSIDS}

    def to_feature_dict(self) -> dict[str, float]:
        """Dosage features named like the cohort columns; NaN if unusable.

        Includes both raw ALT ``<rsid>_dosage`` and modifier
        ``<rsid>_protective_dosage`` columns (used by ``FEATURE_COLUMNS``).
        """
        raw = self.dosages()
        prot = self.protective_dosages()
        out = {
            VARIANTS_BY_RSID[r].dosage_column: (float("nan") if d is None else float(d))
            for r, d in raw.items()
        }
        for r, pdos in prot.items():
            out[VARIANTS_BY_RSID[r].protective_dosage_column] = (
                float("nan") if pdos is None else float(pdos)
            )
        return out

    @property
    def is_hbb_usable(self) -> bool:
        """True if both HBB loci (HbS, HbC) passed QC."""
        return all(self.calls[r].usable_dosage is not None for r in HBB_RSIDS)

    @property
    def all_loci_usable(self) -> bool:
        return all(c.usable_dosage is not None for c in self.calls.values())

    def qc_summary(self) -> dict[str, Any]:
        """Compact QC report suitable for an API response."""
        failed = {r: [f.value for f in c.flags if f in FATAL_FLAGS]
                  for r, c in self.calls.items() if not c.qc_pass}
        return {
            "sample_id": self.sample_id,
            "n_panel_loci": len(self.calls),
            "n_passed": sum(c.qc_pass for c in self.calls.values()),
            "n_failed": len(failed),
            "failed_loci": failed,
            "hbb_usable": self.is_hbb_usable,
            "all_loci_usable": self.all_loci_usable,
            "file_warnings": list(self.warnings),
            "genome_build": self.reference,
        }

    def to_records(self) -> list[dict[str, Any]]:
        """One dict per panel variant (handy for ``pandas.DataFrame``)."""
        return [c.to_dict() for c in self.calls.values()]


# =========================================================================== #
# VCF parsing
# =========================================================================== #
_REQUIRED_COLUMNS = ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
_INFO_DP_RE = re.compile(r"(?:^|;)DP=(\d+)(?:;|$)")


def _normalise_chrom(chrom: str) -> str:
    """``chr11`` / ``Chr11`` / ``11`` -> ``11``."""
    c = chrom.strip()
    return c[3:] if c.lower().startswith("chr") else c


def _opt_int(value: str | None) -> int | None:
    """Parse an optional integer-like VCF value; ``.``/blank/garbage -> ``None``."""
    if value is None:
        return None
    v = value.strip()
    if v in ("", "."):
        return None
    try:
        number = float(v)
    except ValueError:
        return None
    return int(round(number)) if math.isfinite(number) else None


def _parse_column_header(line: str, line_no: int) -> list[str]:
    columns = line.split("\t")
    if len(columns) == 1:
        raise VCFHeaderError(
            f"line {line_no}: #CHROM header must be TAB-delimited (found no tabs)."
        )
    if columns[:8] != _REQUIRED_COLUMNS:
        raise VCFHeaderError(
            f"line {line_no}: first 8 header columns must be {_REQUIRED_COLUMNS}, "
            f"found {columns[:8]}."
        )
    if len(columns) < 10 or columns[8] != "FORMAT":
        raise VCFHeaderError(
            f"line {line_no}: header has no FORMAT/sample columns - genotypes cannot be read."
        )
    return columns


def _build_call(
    spec: VariantSpec,
    fields: Sequence[str],
    sample_col: int,
    thresholds: QCThresholds,
    matched_by_id: bool,
    strict: bool,
) -> GenotypeCall:
    """Create a QC-annotated :class:`GenotypeCall` for one matched record."""
    chrom, pos_s, _rec_id, ref, alt_field, _qual, filt, info = fields[:8]
    call = GenotypeCall(
        rsid=spec.rsid, gene=spec.gene, chrom=_normalise_chrom(chrom),
        pos=int(pos_s), ref=ref.upper(), alt=alt_field, filter=filt,
    )
    flags = call.flags

    if matched_by_id and (call.chrom != spec.chrom or call.pos != spec.pos):
        flags.append(QCFlag.POSITION_MISMATCH)
    if call.ref != spec.ref:
        flags.append(QCFlag.REF_MISMATCH)

    # ---- FILTER ---------------------------------------------------------- #
    if thresholds.require_filter_pass and filt != "PASS":
        if filt in (".", ""):
            if not thresholds.allow_unset_filter:
                flags.append(QCFlag.FILTER_UNSET)
        else:
            flags.append(QCFlag.FILTER_NOT_PASS)

    # ---- FORMAT / sample fields ------------------------------------------ #
    if len(fields) <= sample_col or len(fields) < 10:
        flags.append(QCFlag.MALFORMED_RECORD)
        return call
    keys = fields[8].split(":")
    values = fields[sample_col].split(":")
    sample = dict(zip(keys, values))

    call.dp = _opt_int(sample.get("DP"))
    if call.dp is None:
        match = _INFO_DP_RE.search(info)
        call.dp = int(match.group(1)) if match else None
    call.gq = _opt_int(sample.get("GQ"))

    if thresholds.min_dp is not None:
        if call.dp is None:
            flags.append(QCFlag.DP_MISSING)
        elif call.dp < thresholds.min_dp:
            flags.append(QCFlag.LOW_DP)
    if thresholds.min_gq is not None:
        if call.gq is None:
            flags.append(QCFlag.GQ_MISSING)
        elif call.gq < thresholds.min_gq:
            flags.append(QCFlag.LOW_GQ)

    # ---- Genotype -> dosage ---------------------------------------------- #
    gt_raw = sample.get("GT")
    call.genotype = gt_raw
    if gt_raw is None:
        flags.append(QCFlag.MISSING_GT)
        return call
    try:
        parsed = parse_genotype(gt_raw)
    except VCFRecordError:
        if strict:
            raise
        flags.append(QCFlag.MALFORMED_GT)
        return call

    call.phased = parsed.phased
    if parsed.is_missing:
        flags.append(QCFlag.MISSING_GT)
        return call
    if parsed.is_partially_missing:
        flags.append(QCFlag.PARTIAL_MISSING_GT)
        return call
    if parsed.ploidy != 2:
        flags.append(QCFlag.HAPLOID_GT)
        return call

    alts = [] if alt_field in (".", "") else alt_field.split(",")
    alleles = [a for a in parsed.alleles if a is not None]
    if max(alleles) > len(alts):
        flags.append(QCFlag.MALFORMED_GT)  # GT references a non-existent ALT index
        return call
    alt_index = alts.index(spec.alt) + 1 if spec.alt in alts else None
    if any(a not in (0, alt_index) for a in alleles):
        flags.append(QCFlag.UNEXPECTED_ALLELE)
        return call
    call.dosage = sum(1 for a in alleles if a == alt_index)
    return call


def parse_vcf_lines(
    lines: Iterable[str],
    *,
    source: str = "<memory>",
    sample_id: str | None = None,
    thresholds: QCThresholds | None = None,
    strict: bool = False,
    assume_ref_if_absent: bool = False,
    panel: Sequence[VariantSpec] = PANEL,
) -> ParsedVCF:
    """Parse VCF lines and extract QC-annotated panel genotypes.

    Args:
        lines: Iterable of VCF text lines.
        source: Name used in messages.
        sample_id: Sample column to read; defaults to the first sample.
        thresholds: QC thresholds (defaults to :class:`QCThresholds`).
        strict: If True, malformed data records raise :class:`VCFRecordError`
            instead of being skipped with a warning.
        assume_ref_if_absent: Treat panel loci absent from the file as ``0/0``
            (only valid for gVCF-like/complete-coverage files). Default False:
            an absent locus is *unknown*.
        panel: Variants to extract.

    Returns:
        A :class:`ParsedVCF`.

    Raises:
        VCFHeaderError: Missing/invalid ``##fileformat`` or ``#CHROM`` line, or no samples.
        VCFError: Requested ``sample_id`` not present.
        VCFRecordError: Only in ``strict`` mode.
    """
    thresholds = thresholds or QCThresholds()
    by_id = {v.rsid: v for v in panel}
    by_locus = {(v.chrom, v.pos): v for v in panel}

    warnings: list[str] = []
    file_format: str | None = None
    reference: str | None = None
    columns: list[str] | None = None
    sample_col = -1
    chosen_sample = ""
    calls: dict[str, GenotypeCall] = {}
    n_records = 0
    n_ignored = 0

    def problem(message: str) -> None:
        if strict:
            raise VCFRecordError(f"{source}: {message}")
        warnings.append(message)

    for line_no, raw in enumerate(lines, start=1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue

        if file_format is None:
            match = re.fullmatch(r"##fileformat=VCFv4\.\d+", line.strip())
            if not match:
                raise VCFHeaderError(
                    f"line {line_no}: first line must be '##fileformat=VCFv4.x' "
                    f"(found {line[:40]!r}). Is this a VCF file?"
                )
            file_format = line.strip().split("=", 1)[1]
            continue

        if line.startswith("##"):
            if columns is not None:
                problem(f"line {line_no}: meta-information line after #CHROM header ignored.")
            elif line.startswith("##reference="):
                reference = line.split("=", 1)[1].strip()
            continue

        if line.startswith("#"):
            columns = _parse_column_header(line, line_no)
            samples = columns[9:]
            if sample_id is None:
                chosen_sample = samples[0]
                if len(samples) > 1:
                    warnings.append(
                        f"Multi-sample VCF ({len(samples)} samples): using first sample "
                        f"'{chosen_sample}'."
                    )
            elif sample_id in samples:
                chosen_sample = sample_id
            else:
                raise VCFError(
                    f"Sample '{sample_id}' not found in {source}; available: {samples}"
                )
            sample_col = columns.index(chosen_sample)
            continue

        # ---------------------------- data record ------------------------- #
        if columns is None:
            raise VCFHeaderError(f"line {line_no}: data record before the #CHROM header line.")
        n_records += 1
        fields = line.split("\t")
        if len(fields) < 8:
            problem(f"line {line_no}: record has {len(fields)} columns (<8); skipped.")
            n_ignored += 1
            continue
        try:
            pos = int(fields[1])
        except ValueError:
            problem(f"line {line_no}: non-integer POS {fields[1]!r}; skipped.")
            n_ignored += 1
            continue

        chrom = _normalise_chrom(fields[0])
        spec: VariantSpec | None = None
        matched_by_id = False
        for rec_id in fields[2].split(";"):
            if rec_id in by_id:
                spec, matched_by_id = by_id[rec_id], True
                break
        if spec is None:
            spec = by_locus.get((chrom, pos))
        if spec is None:
            n_ignored += 1
            continue
        if spec.rsid in calls:
            warnings.append(f"line {line_no}: duplicate record for {spec.rsid}; first kept.")
            continue
        try:
            calls[spec.rsid] = _build_call(
                spec, fields, sample_col, thresholds, matched_by_id, strict
            )
        except VCFRecordError as exc:
            raise VCFRecordError(f"{source}:{line_no}: {exc}") from exc

    if file_format is None:
        raise VCFHeaderError(f"{source}: empty file - no '##fileformat' line found.")
    if columns is None:
        raise VCFHeaderError(f"{source}: no '#CHROM' header line found.")

    if reference is None:
        warnings.append("Genome build not declared (##reference missing); assuming GRCh38.")
    elif re.search(r"37|hg19", reference, re.IGNORECASE):
        warnings.append(
            f"Declared reference '{reference}' looks like GRCh37/hg19; panel coordinates "
            "are GRCh38 - results may be unreliable."
        )

    for spec in panel:
        if spec.rsid in calls:
            continue
        if assume_ref_if_absent:
            calls[spec.rsid] = GenotypeCall(
                rsid=spec.rsid, gene=spec.gene, chrom=spec.chrom, pos=spec.pos,
                ref=spec.ref, alt=spec.alt, genotype="0/0", dosage=0,
                flags=[QCFlag.ASSUMED_REF], in_vcf=False,
            )
        else:
            calls[spec.rsid] = GenotypeCall(
                rsid=spec.rsid, gene=spec.gene, chrom=spec.chrom, pos=spec.pos,
                ref=spec.ref, alt=spec.alt, flags=[QCFlag.NOT_IN_VCF], in_vcf=False,
            )

    ordered = {spec.rsid: calls[spec.rsid] for spec in panel}
    return ParsedVCF(
        sample_id=chosen_sample, source=source, file_format=file_format,
        reference=reference, calls=ordered, warnings=warnings,
        n_records_read=n_records, n_records_ignored=n_ignored, thresholds=thresholds,
    )


def parse_vcf_text(text: str, **kwargs: Any) -> ParsedVCF:
    """Parse VCF content supplied as a string. See :func:`parse_vcf_lines`."""
    kwargs.setdefault("source", "<text>")
    return parse_vcf_lines(text.splitlines(), **kwargs)


def parse_vcf_bytes(data: bytes, **kwargs: Any) -> ParsedVCF:
    """Parse VCF content from bytes (plain or gzip), e.g. an uploaded file.

    Raises:
        VCFError: If the bytes are not valid gzip/UTF-8 text.
    """
    kwargs.setdefault("source", "<upload>")
    try:
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        text = data.decode("utf-8-sig")
    except (OSError, EOFError, UnicodeDecodeError) as exc:
        raise VCFError(f"Input is not a valid (gzipped) UTF-8 text VCF: {exc}") from exc
    return parse_vcf_text(text, **kwargs)


def parse_vcf(path: str | Path, **kwargs: Any) -> ParsedVCF:
    """Parse a ``.vcf`` or ``.vcf.gz`` file from disk (streamed line by line).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        VCFError: On unreadable/binary input or any parsing failure.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"VCF file not found: {p}")
    kwargs.setdefault("source", str(p))
    with p.open("rb") as fh:
        is_gzip = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gzip else open
    try:
        with opener(p, "rt", encoding="utf-8-sig") as handle:  # type: ignore[operator]
            return parse_vcf_lines(handle, **kwargs)
    except (UnicodeDecodeError, EOFError, gzip.BadGzipFile) as exc:
        raise VCFError(f"{p} is not a valid (gzipped) UTF-8 text VCF: {exc}") from exc


# =========================================================================== #
# ACMG/AMP evidence combination (Richards et al., 2015, Table 5)
# =========================================================================== #
_ACMG_CODE_RE = re.compile(r"^(PVS|PS|PM|PP|BA|BS|BP)([1-7])$")


def classify_acmg(codes: Iterable[str]) -> str:
    """Combine ACMG/AMP evidence codes into a five-tier classification.

    Implements the combining rules of Richards et al. 2015 (Genet Med), Table 5.
    Conflicting pathogenic and benign evidence yields *Uncertain significance*.

    Args:
        codes: Evidence codes such as ``"PS3"``, ``"PM2"``, ``"BP4"``.

    Returns:
        ``"Pathogenic"``, ``"Likely pathogenic"``, ``"Uncertain significance"``,
        ``"Likely benign"`` or ``"Benign"``.

    Raises:
        ValueError: On an unknown evidence code.
    """
    counts = {k: 0 for k in ("PVS", "PS", "PM", "PP", "BA", "BS", "BP")}
    for code in {str(c).strip().upper() for c in codes}:
        match = _ACMG_CODE_RE.match(code)
        if not match:
            raise ValueError(f"Unknown ACMG evidence code: {code!r}")
        counts[match.group(1)] += 1
    pvs, ps, pm, pp = counts["PVS"], counts["PS"], counts["PM"], counts["PP"]
    ba, bs, bp = counts["BA"], counts["BS"], counts["BP"]

    pathogenic = (
        (pvs >= 1 and (ps >= 1 or pm >= 2 or (pm >= 1 and pp >= 1) or pp >= 2))
        or ps >= 2
        or (ps == 1 and (pm >= 3 or (pm >= 2 and pp >= 2) or (pm >= 1 and pp >= 4)))
    )
    likely_pathogenic = (
        (pvs >= 1 and pm >= 1)
        or (ps == 1 and 1 <= pm <= 2)
        or (ps == 1 and pp >= 2)
        or pm >= 3
        or (pm == 2 and pp >= 2)
        or (pm == 1 and pp >= 4)
    )
    benign = ba >= 1 or bs >= 2
    likely_benign = (bs == 1 and bp >= 1) or bp >= 2

    if (pathogenic or likely_pathogenic) and (benign or likely_benign):
        return "Uncertain significance"
    if pathogenic:
        return "Pathogenic"
    if likely_pathogenic:
        return "Likely pathogenic"
    if benign:
        return "Benign"
    if likely_benign:
        return "Likely benign"
    return "Uncertain significance"


# =========================================================================== #
# HBB diplotype interpretation
# =========================================================================== #
_ALLELE_ORDER = "ASC"

#: label, clinical status, allowed ML class range (inclusive) for each diplotype.
DIPLOTYPE_INFO: dict[str, dict[str, Any]] = {
    "AA": {"label": "Normal (HbAA)", "status": "Unaffected, non-carrier", "class_range": (0, 0)},
    "AS": {"label": "Sickle cell trait (HbAS)", "status": "Carrier", "class_range": (1, 1)},
    "AC": {"label": "Haemoglobin C trait (HbAC)", "status": "Carrier", "class_range": (1, 1)},
    "SS": {"label": "Sickle cell anaemia (HbSS)", "status": "Affected", "class_range": (2, 3)},
    "SC": {"label": "HbSC disease (compound heterozygote)", "status": "Affected", "class_range": (2, 3)},
    "CC": {"label": "HbC disease (HbCC, usually mild)", "status": "Affected (mild)", "class_range": (2, 2)},
}


def _canonical(alleles: Iterable[str]) -> str:
    return "".join(sorted(alleles, key=_ALLELE_ORDER.index))


def hbb_diplotype(dosage_s: int | None, dosage_c: int | None) -> str | None:
    """Derive the HBB diplotype from HbS (rs334 A) and HbC (rs33930165 T) dosages.

    Returns ``None`` if either dosage is unknown.

    Raises:
        GenotypeConsistencyError: If a dosage is outside 0-2 or ``S + C > 2``.
    """
    if dosage_s is None or dosage_c is None:
        return None
    if not (0 <= dosage_s <= 2 and 0 <= dosage_c <= 2) or dosage_s + dosage_c > 2:
        raise GenotypeConsistencyError(
            f"Impossible HBB dosages for a diploid locus: HbS={dosage_s}, HbC={dosage_c}."
        )
    return _canonical("S" * dosage_s + "C" * dosage_c + "A" * (2 - dosage_s - dosage_c))


def _zygosity(dosage: int | None) -> str:
    return {0: "absent", 1: "heterozygous", 2: "homozygous"}.get(dosage, "unknown")  # type: ignore[arg-type]


@dataclass(frozen=True)
class VariantInterpretation:
    """ACMG-style interpretation of one pathogenic-locus variant."""

    rsid: str
    gene: str
    hgvs: str
    dosage: int | None
    zygosity: str
    acmg_codes: tuple[str, ...]
    acmg_class: str


@dataclass(frozen=True)
class ModifierSummary:
    """Weighted HbF-modifier ("protective allele") summary."""

    dosages: dict[str, int | None]
    protective_score: float | None
    tier: str  # favourable / intermediate / unfavourable / indeterminate / not_applicable
    complete: bool
    applicable: bool


@dataclass(frozen=True)
class ClinicalInterpretation:
    """Deterministic interpretation of a patient's panel genotype."""

    interpretable: bool
    diplotype: str | None
    label: str | None
    status: str | None
    inheritance: str
    expected_class_range: tuple[int, int] | None
    variants: tuple[VariantInterpretation, ...]
    modifiers: ModifierSummary
    issues: tuple[str, ...]
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return {
            "interpretable": self.interpretable,
            "diplotype": self.diplotype,
            "label": self.label,
            "status": self.status,
            "inheritance": self.inheritance,
            "expected_class_range": self.expected_class_range,
            "variants": [v.__dict__ | {"acmg_codes": list(v.acmg_codes)} for v in self.variants],
            "modifiers": {
                "dosages": self.modifiers.dosages,
                "protective_score": self.modifiers.protective_score,
                "tier": self.modifiers.tier,
                "complete": self.modifiers.complete,
                "applicable": self.modifiers.applicable,
            },
            "issues": list(self.issues),
            "disclaimer": self.disclaimer,
        }


def _modifier_summary(dosages: Mapping[str, int | None], applicable: bool) -> ModifierSummary:
    """Compute protective score and tier from raw ALT dosages converted to protective dosages."""
    raw_md = {r: dosages.get(r) for r in MODIFIER_RSIDS}
    for r, d in raw_md.items():
        if d is not None and not 0 <= d <= 2:
            raise GenotypeConsistencyError(f"Dosage for {r} must be 0-2, got {d}.")
    md = {r: protective_dosage(r, d) for r, d in raw_md.items()}
    known = {r: d for r, d in md.items() if d is not None}
    complete = len(known) == len(md)
    score = sum(MODIFIER_LOG_HBF_EFFECT[r] * d for r, d in known.items()) if known else None
    if not applicable:
        tier = "not_applicable"
    elif not complete or score is None:
        tier = "indeterminate"
    else:
        lo, hi = MODIFIER_TIER_CUTOFFS
        tier = "favourable" if score >= hi else "intermediate" if score >= lo else "unfavourable"
    return ModifierSummary(
        dosages=md, protective_score=None if score is None else round(score, 4),
        tier=tier, complete=complete, applicable=applicable,
    )


def interpret_genotype(dosages: Mapping[str, int | None]) -> ClinicalInterpretation:
    """Rule-based interpretation of panel dosages (``None`` = unknown / failed QC).

    The Mendelian status is derived **only** from the two HBB loci; the three
    modifier SNPs refine the expected severity tier for HbSS/HbSC patients but
    never change the Mendelian status.
    """
    issues: list[str] = []
    s, c = dosages.get("rs334"), dosages.get("rs33930165")
    for r, d in (("rs334", s), ("rs33930165", c)):
        if d is None:
            issues.append(f"{r} is unknown or failed QC; HBB status cannot be determined.")

    diplotype = hbb_diplotype(s, c)
    info = DIPLOTYPE_INFO.get(diplotype) if diplotype else None

    variants: list[VariantInterpretation] = []
    for rsid in HBB_RSIDS:
        spec = VARIANTS_BY_RSID[rsid]
        codes = CURATED_ACMG_EVIDENCE.get(rsid, ())
        variants.append(
            VariantInterpretation(
                rsid=rsid, gene=spec.gene, hgvs=f"{spec.hgvs_c} ({spec.hgvs_p})",
                dosage=dosages.get(rsid), zygosity=_zygosity(dosages.get(rsid)),
                acmg_codes=tuple(codes),
                acmg_class=classify_acmg(codes) if codes else "Uncertain significance",
            )
        )

    modifiers = _modifier_summary(dosages, applicable=diplotype in ("SS", "SC"))
    if diplotype in ("SS", "SC") and modifiers.tier == "indeterminate":
        issues.append("One or more HbF-modifier SNPs unknown; modifier tier indeterminate.")

    return ClinicalInterpretation(
        interpretable=diplotype is not None,
        diplotype=diplotype,
        label=info["label"] if info else None,
        status=info["status"] if info else None,
        inheritance="Autosomal recessive (HBB, chr11p15.4)",
        expected_class_range=info["class_range"] if info else None,
        variants=tuple(variants),
        modifiers=modifiers,
        issues=tuple(issues),
    )


def interpret_parsed(parsed: ParsedVCF) -> ClinicalInterpretation:
    """Convenience wrapper: interpret only QC-passing genotypes of a :class:`ParsedVCF`."""
    return interpret_genotype(parsed.dosages(usable_only=True))


# =========================================================================== #
# ML guardrail
# =========================================================================== #
@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of constraining an ML prediction by Mendelian rules."""

    ml_class: int
    final_class: int | None
    overridden: bool
    withheld: bool
    expected_range: tuple[int, int] | None
    reason: str


def apply_guardrail(ml_class: int, interpretation: ClinicalInterpretation) -> GuardrailResult:
    """Clamp an ML severity class to what the HBB diplotype permits.

    * AA -> 0 only; AS/AC -> 1 only; SS/SC -> 2 or 3; CC -> 2 only.
    * If HBB cannot be determined (QC failure) the result is **withheld**
      (``final_class=None``) rather than trusting the model blindly.

    Raises:
        ValueError: If ``ml_class`` is not in 0-3.
    """
    if ml_class not in (0, 1, 2, 3):
        raise ValueError(f"ml_class must be 0-3, got {ml_class}")
    rng = interpretation.expected_class_range
    if not interpretation.interpretable or rng is None:
        return GuardrailResult(
            ml_class, None, False, True, None,
            "HBB genotype unavailable after QC; ML output withheld (cannot be verified).",
        )
    lo, hi = rng
    if lo <= ml_class <= hi:
        return GuardrailResult(ml_class, ml_class, False, False, rng,
                               f"ML class consistent with {interpretation.diplotype} genotype.")
    final = min(max(ml_class, lo), hi)
    return GuardrailResult(
        ml_class, final, True, False, rng,
        f"ML class {ml_class} contradicts {interpretation.diplotype} genotype "
        f"(allowed {lo}-{hi}); overridden to {final} by Mendelian rule engine.",
    )


# =========================================================================== #
# Mendelian offspring calculator
# =========================================================================== #
def _transmission(diplotype: str) -> dict[str, Fraction]:
    """Gamete distribution of a parent (each of the two alleles with prob 1/2)."""
    dist: dict[str, Fraction] = {}
    for allele in diplotype:
        dist[allele] = dist.get(allele, Fraction(0)) + Fraction(1, 2)
    return dist


def offspring_hbb_distribution(parent1: str, parent2: str) -> dict[str, Fraction]:
    """Exact offspring HBB diplotype probabilities (Mendel's first law).

    Args:
        parent1: Canonical diplotype, e.g. ``"AS"``.
        parent2: Canonical diplotype.

    Returns:
        Mapping of all six diplotypes to exact :class:`~fractions.Fraction` probabilities.
    """
    for dip in (parent1, parent2):
        if dip not in DIPLOTYPE_INFO:
            raise ValueError(f"Unknown HBB diplotype {dip!r}")
    out = {d: Fraction(0) for d in DIPLOTYPE_INFO}
    for a, pa in _transmission(parent1).items():
        for b, pb in _transmission(parent2).items():
            out[_canonical(a + b)] += pa * pb
    return out


def offspring_modifier_distribution(d1: int, d2: int) -> dict[int, Fraction]:
    """Offspring ALT-dosage distribution at one SNP given the parents' dosages (0-2)."""
    for d in (d1, d2):
        if d not in (0, 1, 2):
            raise ValueError(f"Parental dosage must be 0, 1 or 2; got {d}")
    q1, q2 = Fraction(d1, 2), Fraction(d2, 2)
    return {
        0: (1 - q1) * (1 - q2),
        1: q1 * (1 - q2) + q2 * (1 - q1),
        2: q1 * q2,
    }


def _pct(value: Fraction) -> str:
    return f"{float(value) * 100:g}%"


@dataclass(frozen=True)
class OffspringRisk:
    """Mendelian + polygenic offspring risk for one pregnancy."""

    parent1_diplotype: str
    parent2_diplotype: str
    hbb_distribution: dict[str, float]
    hbb_distribution_fractions: dict[str, str]
    p_sickle_cell_disease: float  # SS + SC
    p_hbss: float
    p_hbsc: float
    p_carrier: float  # AS + AC
    p_unaffected: float  # AA
    p_hbc_disease: float  # CC
    modifier_distributions: dict[str, dict[int, float]] | None
    expected_protective_score: float | None
    p_favourable_modifier_profile: float | None
    summary: str
    notes: tuple[str, ...]
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return dict(self.__dict__)


def compute_offspring_risk(
    parent1: Mapping[str, int | None], parent2: Mapping[str, int | None]
) -> OffspringRisk:
    """Offspring risk from two parents' panel dosages.

    HBB outcomes are exact Mendelian fractions. Modifier SNPs are segregated
    independently per locus (a simplification: rs1427407 and rs766432 are in LD,
    so an exact joint needs phased haplotypes).

    Args:
        parent1: rsID -> usable dosage (``None`` = unknown), e.g. from
            :meth:`ParsedVCF.dosages`.
        parent2: Same for the other parent.

    Raises:
        InsufficientDataError: If either parent's HBB loci are unknown.
        GenotypeConsistencyError: On impossible dosages.
    """
    dips: list[str] = []
    for idx, parent in enumerate((parent1, parent2), start=1):
        dip = hbb_diplotype(parent.get("rs334"), parent.get("rs33930165"))
        if dip is None:
            raise InsufficientDataError(
                f"Parent {idx}: HBB loci unknown or failed QC; Mendelian risk cannot be computed."
            )
        dips.append(dip)

    dist = offspring_hbb_distribution(dips[0], dips[1])
    notes = [
        "Each pregnancy is an independent event; prior affected children do not change the risk.",
        "Assumes true biological parentage, no de novo variants, and no germline mosaicism.",
        "Sickle cell disease here means HbSS or HbSC; S/beta-thalassaemia is not modelled.",
    ]

    # ---- polygenic modifier layer (computed from protective dosages) ------ #
    mod_dists: dict[str, dict[int, Fraction]] | None = {}
    for rsid in MODIFIER_RSIDS:
        d1_alt, d2_alt = parent1.get(rsid), parent2.get(rsid)
        if d1_alt is None or d2_alt is None:
            mod_dists = None
            notes.append("Modifier layer skipped: a modifier SNP is unknown in at least one parent.")
            break
        d1_prot = protective_dosage(rsid, d1_alt)
        d2_prot = protective_dosage(rsid, d2_alt)
        assert d1_prot is not None and d2_prot is not None
        mod_dists[rsid] = offspring_modifier_distribution(d1_prot, d2_prot)

    expected_score: float | None = None
    p_fav: float | None = None
    if mod_dists is not None:
        expected_score = sum(
            MODIFIER_LOG_HBF_EFFECT[r] * float(sum(d * p for d, p in mod_dists[r].items()))
            for r in MODIFIER_RSIDS
        )
        hi = MODIFIER_TIER_CUTOFFS[1]
        favourable = Fraction(0)
        rsids = list(MODIFIER_RSIDS)
        for combo in itertools.product((0, 1, 2), repeat=len(rsids)):
            score = sum(MODIFIER_LOG_HBF_EFFECT[r] * d for r, d in zip(rsids, combo))
            if score >= hi:
                prob = Fraction(1)
                for r, d in zip(rsids, combo):
                    prob *= mod_dists[r][d]
                favourable += prob
        p_fav = float(favourable)
        notes.append(
            "p_favourable_modifier_profile = P(weighted protective score >= favourable cut-off) "
            "for an affected child; assumes the modifier SNPs segregate independently."
        )

    nonzero = {k: v for k, v in dist.items() if v > 0}
    outcomes = ", ".join(f"{_pct(v)} Hb{k}" for k, v in nonzero.items())
    summary = f"Hb{dips[0]} x Hb{dips[1]}: each pregnancy has {outcomes}."

    return OffspringRisk(
        parent1_diplotype=dips[0], parent2_diplotype=dips[1],
        hbb_distribution={k: float(v) for k, v in dist.items()},
        hbb_distribution_fractions={k: str(v) for k, v in dist.items()},
        p_sickle_cell_disease=float(dist["SS"] + dist["SC"]),
        p_hbss=float(dist["SS"]), p_hbsc=float(dist["SC"]),
        p_carrier=float(dist["AS"] + dist["AC"]),
        p_unaffected=float(dist["AA"]), p_hbc_disease=float(dist["CC"]),
        modifier_distributions=(
            None if mod_dists is None
            else {r: {d: float(p) for d, p in m.items()} for r, m in mod_dists.items()}
        ),
        expected_protective_score=None if expected_score is None else round(expected_score, 4),
        p_favourable_modifier_profile=p_fav,
        summary=summary,
        notes=tuple(notes),
    )
