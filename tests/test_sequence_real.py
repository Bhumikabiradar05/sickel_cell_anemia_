"""Offline fixture tests for real-data mode in src/sequence_encoder.py."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.sequence_encoder import (
    TORCH_AVAILABLE,
    build_real_dataset,
    hbb_window,
    plot_ism_heatmap,
    SequenceScorer,
    train_cnn,
    train_kmer_baseline,
    train_position_baseline,
)


def _write_tiny_windows_csv(path: Path) -> None:
    """Create a tiny 3-block (+ holdout) fixture CSV with 101-bp windows."""
    ref_a = hbb_window("A")
    alt_s = hbb_window("S")
    alt_c = hbb_window("C")

    def _mutate(seq: str, idx: int, base: str) -> str:
        return seq[:idx] + base + seq[idx + 1 :]

    rows = [
        # Block 1: 5225400..5225599
        ("rs1", "11", 5225450, ref_a, _mutate(ref_a, 10, "A"), "Pathogenic"),
        ("rs2", "11", 5225460, ref_a, _mutate(ref_a, 15, "C"), "Benign"),
        ("rs3", "11", 5225470, ref_a, _mutate(ref_a, 20, "G"), "Pathogenic"),
        ("rs4", "11", 5225480, ref_a, _mutate(ref_a, 25, "T"), "Benign"),
        # Block 2: 5225800..5225999
        ("rs5", "11", 5225850, ref_a, _mutate(ref_a, 30, "A"), "Pathogenic"),
        ("rs6", "11", 5225860, ref_a, _mutate(ref_a, 35, "C"), "Benign"),
        ("rs7", "11", 5225870, ref_a, _mutate(ref_a, 40, "G"), "Benign"),
        # Block 3: 5226200..5226399
        ("rs8", "11", 5226250, ref_a, _mutate(ref_a, 45, "T"), "Pathogenic"),
        ("rs9", "11", 5226260, ref_a, _mutate(ref_a, 55, "A"), "Benign"),
        ("rs10", "11", 5226270, ref_a, _mutate(ref_a, 60, "C"), "Benign"),
        # Holdouts: rs334 (5227002) and rs33930165 (5227003)
        ("rs334", "11", 5227002, ref_a, alt_s, "Pathogenic"),
        ("rs33930165", "11", 5227003, ref_a, alt_c, "Pathogenic"),
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rsid", "chrom", "pos", "ref_window", "alt_window", "label"])
        w.writerows(rows)


def test_real_dataset_leak_proof_block_split_and_holdouts(tmp_path: Path) -> None:
    csv_path = tmp_path / "windows.csv"
    _write_tiny_windows_csv(csv_path)

    ds = build_real_dataset(csv_path, block_size=200, seed=42, holdout_sickle_hbc=True)
    assert ds.positions_train is not None
    assert ds.positions_val is not None
    assert ds.positions_test is not None

    tr_pos = set(ds.positions_train.tolist())
    va_pos = set(ds.positions_val.tolist())
    te_pos = set(ds.positions_test.tolist())
    assert tr_pos.isdisjoint(va_pos)
    assert tr_pos.isdisjoint(te_pos)
    assert va_pos.isdisjoint(te_pos)

    # Holdout positions must not appear in train/val/test
    all_split_pos = tr_pos | va_pos | te_pos
    assert 5227002 not in all_split_pos
    assert 5227003 not in all_split_pos
    assert ds.holdout_records is not None and len(ds.holdout_records) == 2

    # Both classes present in train/val/test
    assert set(ds.y_train.astype(int).tolist()) == {0, 1}
    assert set(ds.y_val.astype(int).tolist()) == {0, 1}
    assert set(ds.y_test.astype(int).tolist()) == {0, 1}


def test_real_baselines_offline(tmp_path: Path) -> None:
    csv_path = tmp_path / "windows.csv"
    _write_tiny_windows_csv(csv_path)
    ds = build_real_dataset(csv_path, block_size=200, seed=42, holdout_sickle_hbc=True)

    kmer = train_kmer_baseline(ds, k=3, seed=42)
    pos_only = train_position_baseline(ds, seed=42)
    for res in (kmer, pos_only):
        assert set(res.keys()) == {
            "roc_auc",
            "pr_auc",
            "mcc",
            "balanced_accuracy",
            "confusion_matrix",
        }
        assert np.asarray(res["confusion_matrix"]).shape == (2, 2)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_real_cnn_and_ism_offline(tmp_path: Path) -> None:
    csv_path = tmp_path / "windows.csv"
    _write_tiny_windows_csv(csv_path)
    ds = build_real_dataset(csv_path, block_size=200, seed=42, holdout_sickle_hbc=True)

    model, metrics = train_cnn(
        ds, epochs=2, batch_size=4, seed=42, use_class_weights=True
    )
    assert "test_mcc" in metrics and "test_balanced_accuracy" in metrics
    assert np.asarray(metrics["test_confusion_matrix"]).shape == (2, 2)

    scorer = SequenceScorer(model)
    ism_path = plot_ism_heatmap(scorer, hbb_window("A"), tmp_path / "ism.png")
    assert ism_path.is_file() and ism_path.stat().st_size > 1000
