"""Tests for the canonical 1000G + resampled-affected hybrid cohort (--source real_1000g)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS
from src.data_generator import EXPECTED_1000G_UNREL_COUNTS, generate_hybrid_cohort, main


def test_generate_hybrid_cohort_counts_sources_and_weights() -> None:
    df = generate_hybrid_cohort(n_samples=4000, seed=42)

    # Exact row counts: 2,504 real + 1,500 added (1,000 HbSS + 500 HbSC) = 4,004
    assert len(df) == 4004
    assert df["sample_id"].nunique() == 4004

    real = df[df["genotype_source"] == "1000G_real"]
    added = df[df["genotype_source"] == "1000G_real_modifiers_resampled"]
    assert len(real) == 2504
    assert len(added) == 1500
    assert len(real) + len(added) == len(df)

    # Canonical 2,504 unrelated population breakdown
    assert real["population"].value_counts().to_dict() == EXPECTED_1000G_UNREL_COUNTS

    # All 1,500 added affected rows must be AFR only (1,000 HbSS + 500 HbSC)
    assert set(added["population"]) == {"AFR"}
    assert added["hbb_diplotype"].value_counts().to_dict() == {"SS": 1000, "SC": 500}

    # Phenotype modelling & columns
    assert (df["phenotype_source"] == "modelled_from_GWAS_effects").all()
    for col in FEATURE_COLUMNS:
        assert col in df.columns
        assert df[col].isna().sum() == 0

    assert set(FEATURE_COLUMNS).isdisjoint(set(LEAKAGE_COLUMNS))

    # Sampling weights: real = 1.0, added rows down-weighted to true HW rarity
    assert (real["sampling_weight"] == 1.0).all()
    assert (added["sampling_weight"] > 0.0).all()
    assert (added["sampling_weight"] < 0.02).all()

    weighted_ss_freq = df.loc[df["hbb_diplotype"] == "SS", "sampling_weight"].sum() / df["sampling_weight"].sum()
    assert 0.001 < weighted_ss_freq < 0.01


def test_real_1000g_cli_never_overwrites_synthetic_cohort(tmp_path: Path) -> None:
    cohort_dir = tmp_path / "cohort"
    cohort_dir.mkdir(parents=True)
    sentinel = cohort_dir / "sickle_cohort.csv"
    sentinel.write_text("DO_NOT_OVERWRITE\n", encoding="utf-8")

    rc = main(["--source", "real_1000g", "--n", "4000", "--seed", "42", "--cohort-dir", str(cohort_dir)])
    assert rc == 0
    assert sentinel.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE\n"

    out_csv = cohort_dir / "real_hybrid_cohort.csv"
    out_meta = cohort_dir / "real_hybrid_metadata.json"
    assert out_csv.is_file() and out_meta.is_file()

    loaded = pd.read_csv(out_csv)
    assert len(loaded) == 4004
    meta = json.loads(out_meta.read_text(encoding="utf-8"))
    assert meta["total_rows"] == 4004
    assert meta["unique_sample_ids"] == 4004
