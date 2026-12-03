"""Download real genomic reference datasets for Sickle Cell Risk Assessment.

This script fetches five real-world datasets (all on GRCh38) and stores them
under ``data/raw/`` along with a ``MANIFEST.json`` recording source URLs,
download timestamps, file sizes, SHA-256 checksums, and genome builds.

Datasets:
1. ClinVar *HBB* SNVs (GRCh38) filtered to clear Pathogenic/Likely pathogenic
   vs Benign/Likely benign classifications.
2. 101-bp transcript-sense (strand -1) reference and alternate sequence windows
   from the Ensembl REST API for each ClinVar *HBB* SNV.
3. 1000 Genomes population allele frequencies for the 5 panel SNPs from Ensembl.
4. Published HbF / haematological GWAS associations for modifier SNPs from the
   GWAS Catalog REST API v2 (note: legacy v1 returns HTTP 410 Gone).
5. 1000 Genomes GRCh38 high-coverage genotypes for the 5 panel SNPs sliced via
   ``bcftools view -r``, plus the sample-to-population pedigree panel file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

GENOME_BUILD = "GRCh38"
DEFAULT_OUTPUT_DIR = Path("data/raw")
MANIFEST_FILENAME = "MANIFEST.json"

CLINVAR_VCF_URL = (
    "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"
)
ENSEMBL_REST_BASE = "https://rest.ensembl.org"
GWAS_V1_BASE = "https://www.ebi.ac.uk/gwas/rest/api"
GWAS_V2_BASE = "https://www.ebi.ac.uk/gwas/rest/api/v2"
KG_BASE_DIR_URL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/"
)
KG_PANEL_URL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt"
)
KG_2504_INDEX_URL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/1000G_2504_high_coverage.sequence.index"
)

PANEL_RSIDS: tuple[str, ...] = (
    "rs334",
    "rs33930165",
    "rs1427407",
    "rs766432",
    "rs9399137",
)
MODIFIER_RSIDS: tuple[str, ...] = ("rs1427407", "rs766432", "rs9399137")

# Verified GRCh38 coordinates for the 5 panel SNPs.
# Note: rs766432 is at chr2:60492835 on GRCh38 (confirmed via Ensembl & 1000G).
PANEL_COORDS_GRCH38: tuple[dict[str, Any], ...] = (
    {"rsid": "rs334", "chrom": "chr11", "pos": 5227002, "ref": "T", "alt": "A"},
    {"rsid": "rs33930165", "chrom": "chr11", "pos": 5227003, "ref": "C", "alt": "T"},
    {"rsid": "rs1427407", "chrom": "chr2", "pos": 60490908, "ref": "T", "alt": "G"},
    {"rsid": "rs766432", "chrom": "chr2", "pos": 60492835, "ref": "C", "alt": "A"},
    {"rsid": "rs9399137", "chrom": "chr6", "pos": 135097880, "ref": "T", "alt": "C"},
)

COMPLEMENT_MAP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


class DownloadError(RuntimeError):
    """Raised when a remote download or subprocess query fails."""


class ValidationError(ValueError):
    """Raised when a downloaded payload fails format or sanity checks."""


class EndpointChangedError(RuntimeError):
    """Raised when an API endpoint returns 410 Gone or redirects unexpectedly."""


def complement_dna(seq: str) -> str:
    """Return the DNA complement of ``seq`` (preserving length, no reversal)."""
    return seq.translate(COMPLEMENT_MAP)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class PoliteSession:
    """HTTP session wrapper with retries, exponential backoff, and rate limiting."""

    def __init__(
        self,
        min_interval_sec: float = 0.25,
        max_retries: int = 4,
        backoff_factor: float = 1.0,
        timeout: float = 30.0,
    ) -> None:
        self.min_interval_sec = min_interval_sec
        self.timeout = timeout
        self._last_request_ts = 0.0

        self.session = requests.Session()
        retry = Retry(
            total=max_retries,
            backoff_factor=backoff_factor,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST", "HEAD"),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_request_ts = time.monotonic()

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        expected_format: str = "any",
    ) -> requests.Response:
        """Perform a polite GET request and validate status and non-empty body."""
        self._throttle()
        try:
            resp = self.session.get(
                url, headers=headers, params=params, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise DownloadError(f"Request failed for {url}: {exc}") from exc

        if resp.status_code == 410:
            raise EndpointChangedError(
                f"Endpoint {url} returned HTTP 410 Gone: {resp.text[:300]}"
            )
        if resp.status_code != 200:
            raise DownloadError(
                f"HTTP {resp.status_code} from {url}: {resp.text[:300]}"
            )
        if not resp.content:
            raise ValidationError(f"Empty response body from {url}")

        if expected_format == "json":
            try:
                resp.json()
            except ValueError as exc:
                raise ValidationError(
                    f"Expected JSON from {url}, got invalid payload: {resp.text[:200]}"
                ) from exc
        elif expected_format == "html":
            if "<html" not in resp.text.lower() and "href=" not in resp.text.lower():
                raise ValidationError(f"Expected HTML listing from {url}")

        return resp

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """Perform a polite POST with JSON body and validate JSON response."""
        self._throttle()
        req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        try:
            resp = self.session.post(
                url, json=payload, headers=req_headers, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise DownloadError(f"POST request failed for {url}: {exc}") from exc

        if resp.status_code != 200:
            raise DownloadError(
                f"HTTP {resp.status_code} from POST {url}: {resp.text[:300]}"
            )
        if not resp.content:
            raise ValidationError(f"Empty response body from POST {url}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ValidationError(
                f"Expected JSON from POST {url}, got: {resp.text[:200]}"
            ) from exc


def find_bcftools() -> str:
    """Locate the ``bcftools`` executable on PATH or under local ``tools/``."""
    on_path = shutil.which("bcftools")
    if on_path:
        return on_path
    repo_root = Path(__file__).resolve().parent.parent
    candidates = list(repo_root.glob("tools/**/bcftools.exe")) + list(
        repo_root.glob("tools/**/bcftools")
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise DownloadError(
        "bcftools executable not found on PATH or in tools/. "
        "Install bcftools to run remote tabix slicing."
    )


def _bcftools_env() -> dict[str, str]:
    """Build subprocess environment with CURL_CA_BUNDLE from certifi if available."""
    env = os.environ.copy()
    try:
        import certifi

        ca_path = certifi.where()
        env.setdefault("CURL_CA_BUNDLE", ca_path)
        env.setdefault("SSL_CERT_FILE", ca_path)
    except ImportError:
        pass
    return env


def run_bcftools(args: Sequence[str], max_retries: int = 3) -> str:
    """Run bcftools with retries and clear error reporting."""
    exe = find_bcftools()
    cmd = [exe, *args]
    env = _bcftools_env()
    last_err = ""
    for attempt in range(1, max_retries + 1):
        proc = subprocess.run(
            cmd, capture_output=True, text=True, env=env, timeout=120
        )
        if proc.returncode == 0:
            if not proc.stdout.strip():
                raise ValidationError(f"bcftools returned empty output for: {cmd}")
            return proc.stdout
        last_err = proc.stderr.strip()
        logger.warning(
            "bcftools attempt %d/%d failed: %s", attempt, max_retries, last_err
        )
        if attempt < max_retries:
            time.sleep(2**attempt)
    raise DownloadError(f"bcftools failed after {max_retries} attempts: {last_err}")


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load existing MANIFEST.json or return an empty manifest structure."""
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "files" in data:
            return data
    return {"genome_build": GENOME_BUILD, "files": {}}


def record_manifest_entry(
    manifest: dict[str, Any],
    file_path: Path,
    source_url: str,
    genome_build: str = GENOME_BUILD,
) -> None:
    """Update manifest entry for ``file_path`` with size, SHA-256, URL, and build."""
    manifest["files"][file_path.name] = {
        "source_url": source_url,
        "download_date": datetime.now(timezone.utc).isoformat(),
        "file_size": file_path.stat().st_size,
        "sha256": compute_sha256(file_path),
        "genome_build": genome_build,
    }


def save_manifest(manifest: dict[str, Any], manifest_path: Path) -> None:
    """Write MANIFEST.json formatted deterministically."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")


def _classify_clnsig(clnsig: str) -> str | None:
    """Map ClinVar CLNSIG string to 'Pathogenic' or 'Benign', dropping VUS/conflicting."""
    if not clnsig:
        return None
    lower = clnsig.lower()
    if any(
        bad in lower
        for bad in (
            "conflicting",
            "uncertain",
            "not_provided",
            "no_classification",
            "drug_response",
            "risk_factor",
            "association",
            "protective",
            "affects",
        )
    ):
        return None
    has_path = "pathogenic" in lower
    has_benign = "benign" in lower
    if has_path and has_benign:
        return None
    if has_path:
        return "Pathogenic"
    if has_benign:
        return "Benign"
    return None


def _parse_vcf_info(info_str: str) -> dict[str, str]:
    """Parse VCF INFO column key=value pairs."""
    parsed: dict[str, str] = {}
    for item in info_str.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            parsed[k] = v
        elif item:
            parsed[item] = ""
    return parsed


# --------------------------------------------------------------------------- #
# 1. ClinVar HBB variants (GRCh38)
# --------------------------------------------------------------------------- #
def download_clinvar_hbb(
    output_dir: Path,
    manifest: dict[str, Any],
    *,
    force: bool = False,
) -> Path:
    """Download ClinVar GRCh38 HBB SNVs and save filtered CSV + sliced VCF.

    Filters to ``GENEINFO`` containing ``HBB``, single-nucleotide variants
    (``REF`` and ``ALT`` length 1 in ``ACGT``), and clear clinical significance
    (Pathogenic/Likely pathogenic vs Benign/Likely benign; drops VUS/conflicting).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    vcf_out = output_dir / "clinvar_hbb.vcf"
    csv_out = output_dir / "clinvar_hbb_variants.csv"

    if vcf_out.exists() and csv_out.exists() and not force:
        logger.info("Skipping ClinVar HBB (files exist; pass --force to overwrite).")
        return csv_out

    logger.info("Fetching ClinVar GRCh38 HBB region via bcftools remote tabix...")
    vcf_text = run_bcftools(["view", "-r", "11:5224000-5230000", CLINVAR_VCF_URL])
    if "#CHROM" not in vcf_text:
        raise ValidationError("Invalid VCF output from ClinVar remote slice.")

    vcf_out.write_text(vcf_text, encoding="utf-8")
    record_manifest_entry(manifest, vcf_out, CLINVAR_VCF_URL, GENOME_BUILD)

    rows: list[dict[str, Any]] = []
    for line in vcf_text.splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 8:
            continue
        chrom, pos_str, var_id, ref, alt, _qual, _filt, info_str = cols[:8]
        if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
            continue
        info = _parse_vcf_info(info_str)
        geneinfo = info.get("GENEINFO", "")
        # Match HBB gene specifically (e.g., HBB:3043)
        if not re.search(r"(?:^|\|)HBB:\d+", geneinfo):
            continue

        clnsig_raw = info.get("CLNSIG", "")
        label = _classify_clnsig(clnsig_raw)
        if label is None:
            continue

        rs_val = info.get("RS", "")
        rsid = f"rs{rs_val}" if rs_val and not rs_val.startswith("rs") else (rs_val or var_id)
        rows.append(
            {
                "chrom": chrom,
                "pos": int(pos_str),
                "ref": ref,
                "alt": alt,
                "rsid": rsid,
                "clinical_significance": clnsig_raw,
                "review_status": info.get("CLNREVSTAT", ""),
                "hgvs": info.get("CLNHGVS", ""),
                "label": label,
            }
        )

    if not rows:
        raise ValidationError("No ClinVar HBB SNVs remained after filtering.")

    fieldnames = [
        "chrom",
        "pos",
        "ref",
        "alt",
        "rsid",
        "clinical_significance",
        "review_status",
        "hgvs",
        "label",
    ]
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    record_manifest_entry(manifest, csv_out, CLINVAR_VCF_URL, GENOME_BUILD)
    logger.info("Saved %d ClinVar HBB SNVs to %s", len(rows), csv_out)
    return csv_out


# --------------------------------------------------------------------------- #
# 2. Ensembl Reference Sequence Windows (GRCh38, minus strand)
# --------------------------------------------------------------------------- #
def download_ensembl_sequence_windows(
    clinvar_csv: Path,
    output_dir: Path,
    manifest: dict[str, Any],
    session: PoliteSession,
    *,
    force: bool = False,
) -> Path:
    """Fetch 101-bp minus-strand windows from Ensembl for each ClinVar HBB SNV.

    Requests strand ``-1`` (HBB transcript sense) via
    ``/sequence/region/human/<chr>:<start>..<end>:-1`` (using batch POST to
    ``/sequence/region/human`` for efficiency while adhering to the exact
    coordinate format) and complements the VCF ``ref``/``alt`` alleles before
    applying the variant at the centre index (50).

    Verifies that rs334 (chr11:5227002) yields ``GAG -> GTG`` at the centre.
    """
    out_csv = output_dir / "ensembl_hbb_sequence_windows.csv"
    if out_csv.exists() and not force:
        logger.info("Skipping Ensembl sequence windows (file exists; pass --force).")
        return out_csv

    with clinvar_csv.open("r", encoding="utf-8") as fh:
        variants = list(csv.DictReader(fh))

    if not variants:
        raise ValidationError(f"No variants found in {clinvar_csv}")

    # Build unique regions to fetch: <chr>:<start>..<end>:-1
    region_for_key: dict[tuple[str, int], str] = {}
    for row in variants:
        chrom = row["chrom"].replace("chr", "")
        pos = int(row["pos"])
        key = (chrom, pos)
        if key not in region_for_key:
            region_for_key[key] = f"{chrom}:{pos - 50}..{pos + 50}:-1"

    seq_cache: dict[tuple[str, int], str] = {}
    unique_items = list(region_for_key.items())
    batch_size = 50
    post_url = f"{ENSEMBL_REST_BASE}/sequence/region/human"

    logger.info(
        "Fetching %d unique 101-bp minus-strand windows from Ensembl...",
        len(unique_items),
    )
    for idx in range(0, len(unique_items), batch_size):
        batch = unique_items[idx : idx + batch_size]
        regions = [reg for _, reg in batch]
        payload = {"regions": regions}
        resp_json = session.post_json(post_url, payload)
        if not isinstance(resp_json, list) or len(resp_json) != len(batch):
            raise ValidationError(
                f"Ensembl batch sequence response mismatch: expected {len(batch)}, "
                f"got {len(resp_json) if isinstance(resp_json, list) else type(resp_json)}"
            )
        for (key, _reg), item in zip(batch, resp_json):
            seq = item.get("seq", "")
            if len(seq) != 101:
                raise ValidationError(
                    f"Expected 101-bp sequence for {key}, got {len(seq)} bp"
                )
            seq_cache[key] = seq.upper()

    output_rows: list[dict[str, Any]] = []
    rs334_checked = False

    for row in variants:
        chrom = row["chrom"].replace("chr", "")
        pos = int(row["pos"])
        ref_fwd = row["ref"].upper()
        alt_fwd = row["alt"].upper()
        label = row.get("label") or _classify_clnsig(row.get("clinical_significance", ""))
        if not label:
            continue

        ref_minus = complement_dna(ref_fwd)
        alt_minus = complement_dna(alt_fwd)
        ref_window = seq_cache[(chrom, pos)]
        if ref_window[50] != ref_minus:
            raise ValidationError(
                f"Strand/reference mismatch at {chrom}:{pos}: "
                f"Ensembl(-1)[50]={ref_window[50]} vs complement({ref_fwd})={ref_minus}"
            )
        alt_window = ref_window[:50] + alt_minus + ref_window[51:]

        if chrom == "11" and pos == 5227002 and alt_fwd == "A":
            ref_codon = ref_window[49:52]
            alt_codon = alt_window[49:52]
            if ref_codon != "GAG" or alt_codon != "GTG":
                raise ValidationError(
                    f"rs334 centre codon check failed: got {ref_codon}->{alt_codon}, "
                    "expected GAG->GTG"
                )
            rs334_checked = True
            logger.info("Verified rs334 centre codon: %s -> %s", ref_codon, alt_codon)

        output_rows.append(
            {
                "rsid": row["rsid"],
                "chrom": row["chrom"],
                "pos": pos,
                "ref_window": ref_window,
                "alt_window": alt_window,
                "label": label,
            }
        )

    if not rs334_checked:
        raise ValidationError("rs334 (chr11:5227002) was not found in ClinVar HBB SNVs.")

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["rsid", "chrom", "pos", "ref_window", "alt_window", "label"],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    record_manifest_entry(
        manifest,
        out_csv,
        f"{ENSEMBL_REST_BASE}/sequence/region/human/<chr>:<start>..<end>:-1",
        GENOME_BUILD,
    )
    logger.info("Saved %d sequence windows to %s", len(output_rows), out_csv)
    return out_csv


# --------------------------------------------------------------------------- #
# 3. Population Allele Frequencies (Ensembl)
# --------------------------------------------------------------------------- #
def download_population_frequencies(
    output_dir: Path,
    manifest: dict[str, Any],
    session: PoliteSession,
    *,
    rsids: Sequence[str] = PANEL_RSIDS,
    force: bool = False,
) -> tuple[Path, Path]:
    """Fetch 1000 Genomes allele frequencies for panel SNPs from Ensembl."""
    json_out = output_dir / "ensembl_population_frequencies.json"
    csv_out = output_dir / "ensembl_population_frequencies.csv"

    if json_out.exists() and csv_out.exists() and not force:
        logger.info("Skipping Ensembl population frequencies (files exist; pass --force).")
        return json_out, csv_out

    raw_by_rsid: dict[str, Any] = {}
    tidy_rows: list[dict[str, Any]] = []

    for rsid in rsids:
        url = f"{ENSEMBL_REST_BASE}/variation/human/{rsid}?pops=1"
        resp = session.get(
            url,
            headers={"Content-Type": "application/json"},
            expected_format="json",
        )
        data = resp.json()
        if "populations" not in data:
            raise ValidationError(f"Missing 'populations' key in Ensembl response for {rsid}")
        raw_by_rsid[rsid] = data

        for pop_entry in data["populations"]:
            pop_name = str(pop_entry.get("population", ""))
            if "1000GENOMES" not in pop_name.upper():
                continue
            tidy_rows.append(
                {
                    "rsid": rsid,
                    "population": pop_name,
                    "allele": pop_entry.get("allele", ""),
                    "frequency": pop_entry.get("frequency", ""),
                }
            )

    if not tidy_rows:
        raise ValidationError("No 1000 Genomes population frequencies extracted from Ensembl.")

    with json_out.open("w", encoding="utf-8") as fh:
        json.dump(raw_by_rsid, fh, indent=2)
        fh.write("\n")

    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["rsid", "population", "allele", "frequency"]
        )
        writer.writeheader()
        writer.writerows(tidy_rows)

    src = f"{ENSEMBL_REST_BASE}/variation/human/<rsid>?pops=1"
    record_manifest_entry(manifest, json_out, src, GENOME_BUILD)
    record_manifest_entry(manifest, csv_out, src, GENOME_BUILD)
    logger.info("Saved %d 1000G allele-frequency rows to %s", len(tidy_rows), csv_out)
    return json_out, csv_out


# --------------------------------------------------------------------------- #
# 4. GWAS Catalog Associations (v2 REST API)
# --------------------------------------------------------------------------- #
def download_gwas_catalog_associations(
    output_dir: Path,
    manifest: dict[str, Any],
    session: PoliteSession,
    *,
    rsids: Sequence[str] = MODIFIER_RSIDS,
    force: bool = False,
) -> tuple[Path, Path]:
    """Fetch GWAS Catalog associations for HbF modifier SNPs via v2 REST API.

    Note: Legacy GWAS Catalog v1 endpoints (``/gwas/rest/api/...``) now return
    HTTP 410 Gone. This function uses the current documented v2 endpoint:
    ``/gwas/rest/api/v2/associations?rs_id=<rsid>``.
    """
    json_out = output_dir / "gwas_catalog_hbf_associations.json"
    csv_out = output_dir / "gwas_catalog_hbf_associations.csv"

    if json_out.exists() and csv_out.exists() and not force:
        logger.info("Skipping GWAS Catalog associations (files exist; pass --force).")
        return json_out, csv_out

    raw_by_rsid: dict[str, list[dict[str, Any]]] = {}
    tidy_rows: list[dict[str, Any]] = []

    for rsid in rsids:
        all_assocs: list[dict[str, Any]] = []
        next_url: str | None = f"{GWAS_V2_BASE}/associations?rs_id={rsid}&size=100"
        while next_url:
            resp = session.get(
                next_url,
                headers={"Accept": "application/json"},
                expected_format="json",
            )
            page_json = resp.json()
            embedded = page_json.get("_embedded", {})
            assocs = embedded.get("associations", [])
            all_assocs.extend(assocs)
            next_href = page_json.get("_links", {}).get("next", {}).get("href")
            next_url = next_href if next_href and assocs else None

        raw_by_rsid[rsid] = all_assocs
        for assoc in all_assocs:
            reported_traits = assoc.get("reported_trait") or []
            if isinstance(reported_traits, list):
                trait_str = "; ".join(str(t) for t in reported_traits)
            else:
                trait_str = str(reported_traits)
            if not trait_str:
                efo = assoc.get("efo_traits") or []
                trait_str = "; ".join(str(t.get("efo_trait", "")) for t in efo)

            eff_alleles = assoc.get("snp_effect_allele") or []
            eff_str = (
                "; ".join(str(a) for a in eff_alleles)
                if isinstance(eff_alleles, list)
                else str(eff_alleles)
            )
            beta_or = assoc.get("beta")
            if beta_or is None:
                beta_or = assoc.get("or_per_copy_num", "")

            tidy_rows.append(
                {
                    "rsid": rsid,
                    "trait": trait_str,
                    "effect_allele": eff_str,
                    "beta/OR": beta_or if beta_or is not None else "",
                    "p-value": assoc.get("p_value", ""),
                    "PMID": assoc.get("pubmed_id", ""),
                }
            )

    if not tidy_rows:
        raise ValidationError("No GWAS Catalog associations retrieved.")

    with json_out.open("w", encoding="utf-8") as fh:
        json.dump(raw_by_rsid, fh, indent=2)
        fh.write("\n")

    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["rsid", "trait", "effect_allele", "beta/OR", "p-value", "PMID"],
        )
        writer.writeheader()
        writer.writerows(tidy_rows)

    src = f"{GWAS_V2_BASE}/associations?rs_id=<rsid>"
    record_manifest_entry(manifest, json_out, src, GENOME_BUILD)
    record_manifest_entry(manifest, csv_out, src, GENOME_BUILD)
    logger.info("Saved %d GWAS Catalog association rows to %s", len(tidy_rows), csv_out)
    return json_out, csv_out


# --------------------------------------------------------------------------- #
# 5. 1000 Genomes GRCh38 High-Coverage Genotypes
# --------------------------------------------------------------------------- #
def discover_1000g_chr_vcfs(
    session: PoliteSession,
    chroms: Iterable[str] = ("chr2", "chr6", "chr11"),
) -> dict[str, str]:
    """Browse the 1000G GRCh38 directory listing to locate per-chromosome VCF URLs."""
    resp = session.get(KG_BASE_DIR_URL, expected_format="html")
    hrefs = re.findall(r'href="([^"]+\.vcf\.gz)"', resp.text)
    found: dict[str, str] = {}
    for chrom in chroms:
        pattern = re.compile(rf"\.{re.escape(chrom)}\.filtered\..*\.vcf\.gz$")
        matches = [h for h in hrefs if pattern.search(h)]
        if not matches:
            raise ValidationError(
                f"Could not find GRCh38 high-coverage VCF for {chrom} in {KG_BASE_DIR_URL}"
            )
        found[chrom] = KG_BASE_DIR_URL + matches[0]
    return found


def _gt_to_dosage(gt_str: str) -> int | None:
    """Convert VCF GT string (e.g. '0|1', '1/1', '0|0') to ALT allele count (0, 1, 2)."""
    gt_only = gt_str.split(":", 1)[0]
    alleles = re.split(r"[/|]", gt_only)
    if len(alleles) != 2 or "." in alleles:
        return None
    return sum(1 for a in alleles if a != "0")


def download_1000g_genotypes(
    output_dir: Path,
    manifest: dict[str, Any],
    session: PoliteSession,
    *,
    force: bool = False,
) -> tuple[Path, Path, Path]:
    """Slice 5 panel SNPs from 1000G GRCh38 high-coverage VCFs and save dosages CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_out = output_dir / "1000g_3202_samples_ped_population.txt"
    vcf_out = output_dir / "1000g_panel_snps.vcf"
    csv_out = output_dir / "1000g_panel_dosages.csv"

    if panel_out.exists() and vcf_out.exists() and csv_out.exists() and not force:
        logger.info("Skipping 1000G genotypes (files exist; pass --force).")
        return panel_out, vcf_out, csv_out

    # 1. Sample-to-population panel file
    panel_resp = session.get(KG_PANEL_URL)
    if "SampleID" not in panel_resp.text or "Population" not in panel_resp.text:
        raise ValidationError(f"Unexpected 1000G panel file format from {KG_PANEL_URL}")
    panel_out.write_text(panel_resp.text, encoding="utf-8")
    record_manifest_entry(manifest, panel_out, KG_PANEL_URL, GENOME_BUILD)

    sample_to_pop: dict[str, str] = {}
    with panel_out.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=" ")
        for row in reader:
            sid = row.get("SampleID", "").strip()
            pop = row.get("Population", "").strip()
            if sid and pop:
                sample_to_pop[sid] = pop

    # 2. Discover per-chromosome VCF URLs from directory listing
    chr_urls = discover_1000g_chr_vcfs(session, ("chr2", "chr6", "chr11"))

    # Group target positions by chromosome
    targets_by_chrom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for spec in PANEL_COORDS_GRCH38:
        targets_by_chrom[spec["chrom"]].append(spec)

    header_lines: list[str] = []
    vcf_samples: list[str] = []
    record_lines: list[str] = []
    dosages_by_sample: dict[str, dict[str, int | None]] = {}

    pos_to_rsid = {
        (spec["chrom"], spec["pos"]): spec["rsid"] for spec in PANEL_COORDS_GRCH38
    }

    for chrom, specs in targets_by_chrom.items():
        url = chr_urls[chrom]
        for spec in specs:
            region = f"{chrom}:{spec['pos']}-{spec['pos']}"
            logger.info("Slicing %s (%s) from %s...", spec["rsid"], region, chrom)
            sliced = run_bcftools(["view", "-r", region, url])
            for line in sliced.splitlines():
                if line.startswith("##"):
                    if chrom == "chr11" and spec["pos"] == 5227002:
                        header_lines.append(line)
                    continue
                if line.startswith("#CHROM"):
                    cols = line.split("\t")
                    if not vcf_samples:
                        header_lines.append(line)
                        vcf_samples = cols[9:]
                        for s in vcf_samples:
                            dosages_by_sample[s] = {}
                    continue
                cols = line.split("\t")
                rec_chrom, rec_pos_s, _vid, rec_ref, rec_alt = cols[:5]
                rec_pos = int(rec_pos_s)
                # Filter out overlapping SVs or non-SNV records at that coordinate
                if (rec_chrom, rec_pos) not in pos_to_rsid:
                    continue
                if len(rec_ref) != 1 or len(rec_alt) != 1 or rec_alt.startswith("<"):
                    continue
                rsid = pos_to_rsid[(rec_chrom, rec_pos)]
                record_lines.append(line)
                for sample_name, gt_field in zip(vcf_samples, cols[9:]):
                    dosages_by_sample[sample_name][f"{rsid}_dosage"] = _gt_to_dosage(
                        gt_field
                    )

    if len(record_lines) != len(PANEL_COORDS_GRCH38):
        raise ValidationError(
            f"Expected {len(PANEL_COORDS_GRCH38)} SNV records in 1000G slice, "
            f"got {len(record_lines)}"
        )

    vcf_out.write_text("\n".join(header_lines + record_lines) + "\n", encoding="utf-8")
    record_manifest_entry(manifest, vcf_out, KG_BASE_DIR_URL, GENOME_BUILD)

    dosage_cols = [f"{rs}_dosage" for rs in PANEL_RSIDS]
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample", "population", *dosage_cols])
        writer.writeheader()
        for sample_name in vcf_samples:
            row_out: dict[str, Any] = {
                "sample": sample_name,
                "population": sample_to_pop.get(sample_name, "UNKNOWN"),
            }
            for col in dosage_cols:
                val = dosages_by_sample[sample_name].get(col)
                row_out[col] = "" if val is None else val
            writer.writerow(row_out)

    record_manifest_entry(manifest, csv_out, KG_BASE_DIR_URL, GENOME_BUILD)
    logger.info(
        "Saved %d 1000G samples (%d SNPs) to %s",
        len(vcf_samples),
        len(record_lines),
        csv_out,
    )
    return panel_out, vcf_out, csv_out


def parse_vcf_unrel_counts(vcf_path: Path) -> dict[str, int]:
    """Read ``AN_<SUPERPOP>_unrel`` diploid sample counts from ``1000g_panel_snps.vcf``."""
    if not vcf_path.is_file():
        raise FileNotFoundError(f"1000G VCF not found: {vcf_path}")
    with vcf_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            info = _parse_vcf_info(cols[7])
            counts: dict[str, int] = {}
            for pop in ("AFR", "AMR", "EAS", "EUR", "SAS"):
                key = f"AN_{pop}_unrel"
                if key in info:
                    counts[pop] = int(info[key]) // 2
            if counts:
                return counts
    raise ValidationError(f"No AN_*_unrel INFO tags found in {vcf_path}")


def download_1000g_unrelated_ids(
    output_dir: Path,
    manifest: dict[str, Any],
    session: PoliteSession,
    *,
    force: bool = False,
) -> Path:
    """Fetch the canonical 2,504 unrelated 1000G sample IDs from the Phase 3 high-coverage index.

    Cross-checks extracted sample counts per super-population against ``AN_*_unrel``
    tags in ``1000g_panel_snps.vcf`` and ``1000g_3202_samples_ped_population.txt``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    unrel_out = output_dir / "1000g_2504_unrelated_samples.txt"
    if unrel_out.exists() and not force:
        logger.info("Skipping 1000G 2,504 unrelated sample list (file exists; pass --force).")
        return unrel_out

    resp = session.get(KG_2504_INDEX_URL)
    lines = [ln for ln in resp.text.splitlines() if ln.strip() and not ln.startswith("##")]
    if not lines:
        raise ValidationError(f"Empty sequence index from {KG_2504_INDEX_URL}")
    header = lines[0].lstrip("#").split("\t")
    if "SAMPLE_NAME" not in header:
        raise ValidationError(f"Missing SAMPLE_NAME column in {KG_2504_INDEX_URL}")
    sample_idx = header.index("SAMPLE_NAME")
    sample_ids = sorted({ln.split("\t")[sample_idx].strip() for ln in lines[1:] if ln.split("\t")[sample_idx].strip()})
    if len(sample_ids) != 2504:
        raise ValidationError(f"Expected 2,504 unrelated sample IDs, got {len(sample_ids)}")

    ped_path = output_dir / "1000g_3202_samples_ped_population.txt"
    if not ped_path.is_file():
        raise FileNotFoundError(f"Missing 1000G PED file: {ped_path}")
    ped_meta: dict[str, tuple[str, str]] = {}
    with ped_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=" "):
            sid = row.get("SampleID", "").strip()
            if sid:
                ped_meta[sid] = (row.get("Population", "").strip(), row.get("Superpopulation", "").strip())

    missing = [sid for sid in sample_ids if sid not in ped_meta]
    if missing:
        raise ValidationError(f"Unrelated sample IDs missing from PED: {missing[:5]}")

    pop_counts: Counter[str] = Counter(ped_meta[sid][1] for sid in sample_ids)
    vcf_path = output_dir / "1000g_panel_snps.vcf"
    if vcf_path.is_file():
        expected = parse_vcf_unrel_counts(vcf_path)
        if dict(pop_counts) != expected:
            raise ValidationError(
                f"Superpopulation mismatch between 2,504 index {dict(pop_counts)} and VCF AN_*_unrel {expected}"
            )

    with unrel_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["sample_id", "population", "superpopulation"])
        for sid in sample_ids:
            pop, superpop = ped_meta[sid]
            writer.writerow([sid, pop, superpop])

    record_manifest_entry(manifest, unrel_out, KG_2504_INDEX_URL, GENOME_BUILD)
    logger.info("Saved %d canonical 1000G unrelated IDs (%s) to %s", len(sample_ids), dict(sorted(pop_counts.items())), unrel_out)
    return unrel_out


# --------------------------------------------------------------------------- #
# Summary Table
# --------------------------------------------------------------------------- #
def _count_rows(path: Path) -> int:
    """Count data rows for CSV, JSON, TXT, or VCF files."""
    if not path.exists():
        return 0
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8") as fh:
            return max(0, sum(1 for _ in fh) - 1)
    if suffix == ".txt":
        with path.open("r", encoding="utf-8") as fh:
            return max(0, sum(1 for _ in fh) - 1)
    if suffix == ".vcf":
        with path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip() and not line.startswith("#"))
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "files" in data:
            return len(data["files"])
        if isinstance(data, dict):
            return len(data)
        if isinstance(data, list):
            return len(data)
    return 0


def print_summary(output_dir: Path, manifest: dict[str, Any]) -> None:
    """Print summary table: rows per file, ClinVar class counts, rs334 carriers."""
    print("\n" + "=" * 72)
    print("REAL DATA DOWNLOAD SUMMARY (GRCh38)")
    print("=" * 72)
    print(f"{'File':<45} {'Rows/Entries':>12} {'Size (bytes)':>13}")
    print("-" * 72)
    for fname in sorted(manifest.get("files", {}).keys()):
        fpath = output_dir / fname
        rows = _count_rows(fpath)
        size = fpath.stat().st_size if fpath.exists() else 0
        print(f"{fname:<45} {rows:>12,} {size:>13,}")

    clinvar_csv = output_dir / "clinvar_hbb_variants.csv"
    if clinvar_csv.exists():
        counts: Counter[str] = Counter()
        with clinvar_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                counts[row["label"]] += 1
        print("\nClinVar HBB SNV Label Counts:")
        print("-" * 36)
        for label, cnt in sorted(counts.items()):
            print(f"  {label:<20} {cnt:>10,}")

    dosages_csv = output_dir / "1000g_panel_dosages.csv"
    if dosages_csv.exists():
        pop_total: Counter[str] = Counter()
        pop_carriers: Counter[str] = Counter()
        with dosages_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pop = row["population"]
                pop_total[pop] += 1
                dos_str = row.get("rs334_dosage", "")
                if dos_str != "" and int(dos_str) >= 1:
                    pop_carriers[pop] += 1
        print("\n1000 Genomes rs334 (HbS) Carriers per Population:")
        print("-" * 52)
        print(f"  {'Population':<12} {'Carriers':>10} {'Total':>10} {'Carrier %':>12}")
        for pop in sorted(pop_total.keys()):
            tot = pop_total[pop]
            car = pop_carriers[pop]
            pct = (100.0 * car / tot) if tot else 0.0
            if car > 0:
                print(f"  {pop:<12} {car:>10,} {tot:>10,} {pct:>11.2f}%")
        print(
            f"  {'ALL':<12} {sum(pop_carriers.values()):>10,} "
            f"{sum(pop_total.values()):>10,} "
            f"{(100.0 * sum(pop_carriers.values()) / sum(pop_total.values())):>11.2f}%"
        )
    print("=" * 72 + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download real GRCh38 datasets for Sickle Cell Risk Assessment."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write downloaded files and MANIFEST.json (default: data/raw)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files under output-dir.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for downloading all five real datasets and writing MANIFEST.json."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    output_dir: Path = args.output_dir
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest = load_manifest(manifest_path)
    session = PoliteSession(min_interval_sec=0.25)

    clinvar_csv = download_clinvar_hbb(output_dir, manifest, force=args.force)
    download_ensembl_sequence_windows(
        clinvar_csv, output_dir, manifest, session, force=args.force
    )
    download_population_frequencies(
        output_dir, manifest, session, force=args.force
    )
    download_gwas_catalog_associations(
        output_dir, manifest, session, force=args.force
    )
    download_1000g_genotypes(output_dir, manifest, session, force=args.force)
    download_1000g_unrelated_ids(output_dir, manifest, session, force=args.force)

    save_manifest(manifest, manifest_path)
    print_summary(output_dir, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
