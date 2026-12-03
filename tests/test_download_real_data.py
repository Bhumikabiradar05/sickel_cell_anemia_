"""Offline unit tests for scripts/download_real_data.py using small fixtures."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import download_real_data as drd  # noqa: E402


def _make_101bp_rs334_minus_window() -> str:
    """Return a 101-bp minus-strand window centred on GAG (index 50 = 'A')."""
    # 49 bases + 'GAG' (indices 49, 50, 51) + 49 bases = 101 bp
    left = "C" * 49
    codon = "GAG"
    right = "T" * 49
    seq = left + codon + right
    assert len(seq) == 101
    assert seq[49:52] == "GAG"
    assert seq[50] == "A"
    return seq


def test_classify_clnsig() -> None:
    assert drd._classify_clnsig("Pathogenic") == "Pathogenic"
    assert drd._classify_clnsig("Likely_pathogenic") == "Pathogenic"
    assert drd._classify_clnsig("Pathogenic/Likely_pathogenic") == "Pathogenic"
    assert drd._classify_clnsig("Benign") == "Benign"
    assert drd._classify_clnsig("Likely_benign") == "Benign"
    assert drd._classify_clnsig("Benign/Likely_benign") == "Benign"
    # Drop VUS, conflicting, and ambiguous entries
    assert drd._classify_clnsig("Uncertain_significance") is None
    assert drd._classify_clnsig("Conflicting_classifications_of_pathogenicity") is None
    assert drd._classify_clnsig("Pathogenic/Benign") is None
    assert drd._classify_clnsig("not_provided") is None
    assert drd._classify_clnsig("") is None


def test_complement_dna_and_gt_to_dosage() -> None:
    assert drd.complement_dna("ACGTN") == "TGCAN"
    assert drd._gt_to_dosage("0|0") == 0
    assert drd._gt_to_dosage("0|1") == 1
    assert drd._gt_to_dosage("1/0") == 1
    assert drd._gt_to_dosage("1|1") == 2
    assert drd._gt_to_dosage("0|1:35:99") == 1
    assert drd._gt_to_dosage("./.") is None


def test_manifest_record_and_validation(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.csv"
    sample_file.write_text("col1,col2\n1,2\n", encoding="utf-8")

    manifest = drd.load_manifest(tmp_path / "MANIFEST.json")
    drd.record_manifest_entry(
        manifest, sample_file, "https://example.org/sample.csv", "GRCh38"
    )
    manifest_path = tmp_path / "MANIFEST.json"
    drd.save_manifest(manifest, manifest_path)

    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["genome_build"] == "GRCh38"
    entry = loaded["files"]["sample.csv"]
    assert set(entry.keys()) == {
        "source_url",
        "download_date",
        "file_size",
        "sha256",
        "genome_build",
    }
    assert entry["file_size"] == sample_file.stat().st_size
    assert entry["sha256"] == hashlib.sha256(sample_file.read_bytes()).hexdigest()
    assert entry["genome_build"] == "GRCh38"


def test_polite_session_response_verification() -> None:
    session = drd.PoliteSession(min_interval_sec=0.0, max_retries=0)

    resp_410 = MagicMock(status_code=410, text="Gone", content=b"Gone")
    session.session.get = MagicMock(return_value=resp_410)
    with pytest.raises(drd.EndpointChangedError):
        session.get("https://example.org/v1")

    resp_empty = MagicMock(status_code=200, text="", content=b"")
    session.session.get = MagicMock(return_value=resp_empty)
    with pytest.raises(drd.ValidationError):
        session.get("https://example.org/empty")

    resp_bad_json = MagicMock(status_code=200, text="not json", content=b"not json")
    resp_bad_json.json.side_effect = ValueError("bad json")
    session.session.get = MagicMock(return_value=resp_bad_json)
    with pytest.raises(drd.ValidationError):
        session.get("https://example.org/json", expected_format="json")


def test_clinvar_and_sequence_windows_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vcf = "\n".join(
        [
            "##fileformat=VCFv4.1",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "11\t5227002\t15333\tT\tA\t.\t.\tCLNHGVS=NC_000011.10:g.5227002T>A;CLNREVSTAT=reviewed_by_expert_panel;CLNSIG=Pathogenic;GENEINFO=HBB:3043;RS=334",
            "11\t5227002\t99999\tT\tG\t.\t.\tCLNHGVS=NC_000011.10:g.5227002T>G;CLNREVSTAT=single_submitter;CLNSIG=Pathogenic;GENEINFO=HBB:3043;RS=334",
            "11\t5227004\t1620530\tA\tG\t.\t.\tCLNHGVS=NC_000011.10:g.5227004A>G;CLNREVSTAT=single_submitter;CLNSIG=Likely_benign;GENEINFO=HBB:3043;RS=2133589583",
            # Should be dropped: VUS, deletion, and non-HBB gene
            "11\t5227010\t1\tC\tT\t.\t.\tCLNSIG=Uncertain_significance;GENEINFO=HBB:3043;RS=111",
            "11\t5227012\t2\tCA\tC\t.\t.\tCLNSIG=Pathogenic;GENEINFO=HBB:3043;RS=222",
            "11\t5227015\t3\tG\tA\t.\t.\tCLNSIG=Pathogenic;GENEINFO=HBD:3045;RS=333",
        ]
    )
    monkeypatch.setattr(drd, "run_bcftools", lambda args: fake_vcf)

    manifest = drd.load_manifest(tmp_path / "MANIFEST.json")
    clinvar_csv = drd.download_clinvar_hbb(tmp_path, manifest, force=True)

    with clinvar_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert set(rows[0].keys()) >= {
        "chrom",
        "pos",
        "ref",
        "alt",
        "rsid",
        "clinical_significance",
        "review_status",
        "hgvs",
        "label",
    }

    # Test no-overwrite behavior when force=False
    clinvar_csv.write_text("sentinel\n", encoding="utf-8")
    drd.download_clinvar_hbb(tmp_path, manifest, force=False)
    assert clinvar_csv.read_text(encoding="utf-8") == "sentinel\n"

    # Re-generate clean CSV for sequence window test
    drd.download_clinvar_hbb(tmp_path, manifest, force=True)

    # Sequence window test with fake Ensembl POST
    win_5227002 = _make_101bp_rs334_minus_window()
    # At pos 5227004, ref_fwd='A' -> ref_minus='T' at index 50
    win_5227004 = ("A" * 50) + "T" + ("G" * 50)

    mock_session = MagicMock(spec=drd.PoliteSession)
    mock_session.post_json.return_value = [
        {"seq": win_5227002},
        {"seq": win_5227004},
    ]

    seq_csv = drd.download_ensembl_sequence_windows(
        clinvar_csv, tmp_path, manifest, mock_session, force=True
    )
    with seq_csv.open("r", encoding="utf-8") as fh:
        seq_rows = list(csv.DictReader(fh))
    assert len(seq_rows) == 3
    rs334_row = seq_rows[0]
    assert len(rs334_row["ref_window"]) == 101
    assert len(rs334_row["alt_window"]) == 101
    assert rs334_row["ref_window"][49:52] == "GAG"
    assert rs334_row["alt_window"][49:52] == "GTG"
    assert rs334_row["label"] == "Pathogenic"


def test_population_gwas_and_1000g_formats_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = drd.load_manifest(tmp_path / "MANIFEST.json")

    # 3. Population frequencies fixture
    pop_session = MagicMock(spec=drd.PoliteSession)
    pop_session.get.return_value = MagicMock(
        json=lambda: {
            "populations": [
                {"population": "1000GENOMES:phase_3:YRI", "allele": "A", "frequency": 0.12},
                {"population": "gnomADe:afr", "allele": "A", "frequency": 0.05},
            ]
        }
    )
    pop_json, pop_csv = drd.download_population_frequencies(
        tmp_path, manifest, pop_session, rsids=["rs334"], force=True
    )
    assert pop_json.exists()
    with pop_csv.open("r", encoding="utf-8") as fh:
        pop_rows = list(csv.DictReader(fh))
    assert pop_rows == [
        {
            "rsid": "rs334",
            "population": "1000GENOMES:phase_3:YRI",
            "allele": "A",
            "frequency": "0.12",
        }
    ]

    # 4. GWAS Catalog v2 fixture
    gwas_session = MagicMock(spec=drd.PoliteSession)
    gwas_session.get.return_value = MagicMock(
        json=lambda: {
            "_embedded": {
                "associations": [
                    {
                        "reported_trait": ["Fetal hemoglobin levels"],
                        "snp_effect_allele": ["rs766432-C"],
                        "beta": "0.24 unit increase",
                        "p_value": 2e-100,
                        "pubmed_id": "40025045",
                    }
                ]
            },
            "_links": {},
        }
    )
    gwas_json, gwas_csv = drd.download_gwas_catalog_associations(
        tmp_path, manifest, gwas_session, rsids=["rs766432"], force=True
    )
    assert gwas_json.exists()
    with gwas_csv.open("r", encoding="utf-8") as fh:
        gwas_rows = list(csv.DictReader(fh))
    assert gwas_rows[0]["rsid"] == "rs766432"
    assert gwas_rows[0]["PMID"] == "40025045"
    assert set(gwas_rows[0].keys()) == {
        "rsid",
        "trait",
        "effect_allele",
        "beta/OR",
        "p-value",
        "PMID",
    }

    # 5. 1000 Genomes fixture
    panel_txt = (
        "FamilyID SampleID FatherID MotherID Sex Population Superpopulation\n"
        "HG00096 HG00096 0 0 1 GBR EUR\n"
        "NA18486 NA18486 0 0 1 YRI AFR\n"
    )
    dir_html = (
        '<a href="1kGP_high_coverage_Illumina.chr2.filtered.SNV_INDEL_SV_phased_panel.vcf.gz">chr2</a>'
        '<a href="1kGP_high_coverage_Illumina.chr6.filtered.SNV_INDEL_SV_phased_panel.vcf.gz">chr6</a>'
        '<a href="1kGP_high_coverage_Illumina.chr11.filtered.SNV_INDEL_SV_phased_panel.vcf.gz">chr11</a>'
    )
    kg_session = MagicMock(spec=drd.PoliteSession)
    kg_session.get.side_effect = [
        MagicMock(text=panel_txt),
        MagicMock(text=dir_html),
    ]

    vcf_header = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG00096\tNA18486\n"
    mock_records = {
        "chr2:60490908-60490908": vcf_header + "chr2\t60490908\t2:60490908:T:G\tT\tG\t.\tPASS\t.\tGT\t0|0\t0|1\n",
        "chr2:60492835-60492835": vcf_header + "chr2\t60492835\t2:60492835:C:A\tC\tA\t.\tPASS\t.\tGT\t1|1\t0|0\n",
        "chr6:135097880-135097880": vcf_header + "chr6\t135097880\t6:135097880:T:C\tT\tC\t.\tPASS\t.\tGT\t0|1\t0|0\n",
        "chr11:5227002-5227002": vcf_header + "chr11\t5227002\t11:5227002:T:A\tT\tA\t.\tPASS\t.\tGT\t0|0\t0|1\n",
        "chr11:5227003-5227003": vcf_header + "chr11\t5227003\t11:5227003:C:T\tC\tT\t.\tPASS\t.\tGT\t0|0\t0|0\n",
    }
    monkeypatch.setattr(
        drd, "run_bcftools", lambda args: mock_records[args[2]]
    )

    panel_out, vcf_out, dosages_csv = drd.download_1000g_genotypes(
        tmp_path, manifest, kg_session, force=True
    )
    assert panel_out.exists()
    assert vcf_out.exists()
    with dosages_csv.open("r", encoding="utf-8") as fh:
        dos_rows = list(csv.DictReader(fh))
    assert len(dos_rows) == 2
    assert dos_rows[1]["sample"] == "NA18486"
    assert dos_rows[1]["population"] == "YRI"
    assert dos_rows[1]["rs334_dosage"] == "1"
    assert dos_rows[0]["rs766432_dosage"] == "2"


def test_parse_vcf_unrel_counts_and_download_unrelated_ids_offline(tmp_path: Path) -> None:
    ped_path = tmp_path / "1000g_3202_samples_ped_population.txt"
    rows = ["FamilyID SampleID FatherID MotherID Sex Population Superpopulation"]
    expected = {"AFR": 661, "AMR": 347, "EAS": 504, "EUR": 503, "SAS": 489}
    idx_lines = ["##file", "#ENA_FILE_PATH\tSAMPLE_NAME\tPOPULATION"]
    counter = 0
    for sp, count in expected.items():
        for i in range(count):
            counter += 1
            sid = f"S{counter:04d}"
            rows.append(f"F{counter} {sid} 0 0 1 {sp}1 {sp}")
            # Add trailing whitespace on a sample to verify stripping
            raw_sid = f"{sid} " if i == 0 else sid
            idx_lines.append(f"ftp://example/{sid}.cram\t{raw_sid}\t{sp}1")
    # Extra related sample in PED excluded from the 2,504 index
    rows.append("F1 REL0001 S0001 0 1 AFR1 AFR")
    ped_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    vcf_path = tmp_path / "1000g_panel_snps.vcf"
    info_tag = ";".join(f"AN_{sp}_unrel={cnt * 2}" for sp, cnt in expected.items())
    vcf_path.write_text(
        f"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0001\n"
        f"chr11\t5227002\t11:5227002:T:A\tT\tA\t.\t.\t{info_tag}\tGT\t0|0\n",
        encoding="utf-8",
    )
    assert drd.parse_vcf_unrel_counts(vcf_path) == expected

    manifest = drd.load_manifest(tmp_path / "MANIFEST.json")
    session = MagicMock(spec=drd.PoliteSession)
    session.get.return_value = MagicMock(text="\n".join(idx_lines) + "\n")

    out_path = drd.download_1000g_unrelated_ids(tmp_path, manifest, session, force=True)
    assert out_path.is_file()
    with out_path.open("r", encoding="utf-8") as fh:
        saved = list(csv.DictReader(fh, delimiter="\t"))
    assert len(saved) == 2504
    assert len({r["sample_id"] for r in saved}) == 2504
