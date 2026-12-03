"""DNA sequence module: one-hot encoding + lightweight 1D-CNN (PyTorch).

The CNN scores a **101-bp transcript-sense window centred on HBB c.20**
(``-50 .. +50`` around the HbS site) and outputs the probability that the window
carries a curated pathogenic variant.

Training data (synthetic, built here)
-------------------------------------
* **Pathogenic (label 1):** the HBB reference window carrying one of three curated
  variants - ``c.20A>T`` (HbS, Glu6Val), ``c.19G>A`` (HbC, Glu6Lys) or
  ``c.52A>T`` (Lys17Ter, a beta-zero-thalassaemia nonsense variant).
* **Non-pathogenic (label 0):** the reference window, or the reference window with
  one *synonymous* substitution (enumerated from the codon table).
* Both classes receive random background substitutions (default 3 % of positions,
  never at the curated codons) so the network cannot rely on a memorised string.

.. important::
   This is a *proof-of-concept sequence module*. With only three pathogenic
   variants it learns "codon-6 Glu->Val/Lys or Lys17->Stop", **not** general
   pathogenicity, and it will not generalise to unseen variants. Use
   ``holdout_variant`` to demonstrate that limitation honestly. The reference
   fragment below is typed from NM_000518 and is self-checked against the codon
   table, but please confirm it against NCBI/Ensembl before citing it.

PyTorch is imported lazily: encoding and dataset functions work without it.

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.**
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import DISCLAIMER, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR

try:  # pragma: no cover - exercised only where torch is installed
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

__all__ = [
    "WINDOW", "IN_CHANNELS", "BASES", "REFERENCE_WINDOW", "TORCH_AVAILABLE", "SequenceVariant", "PATHOGENIC_VARIANTS",
    "one_hot_encode", "one_hot_batch", "encode_pair", "encode_pair_batch",
    "reverse_complement", "hbb_window",
    "apply_variant", "enumerate_synonymous_variants", "build_dataset",
    "SequenceDataset", "build_real_dataset", "evaluate_binary_classifier",
    "train_kmer_baseline", "train_position_baseline", "plot_ism_heatmap",
    "HBBVariantCNN", "train_cnn", "save_cnn", "SequenceScorer",
]

BASES = "ACGT"
WINDOW = 101
IN_CHANNELS = 12  # 4 (ref) + 4 (alt) + 4 (alt - ref)
_BASE_INDEX = {b: i for i, b in enumerate(BASES)}
_COMP = str.maketrans("ACGTacgtN", "TGCAtgcaN")

# --------------------------------------------------------------------------- #
# HBB reference (transcript sense, NM_000518 5' end): 50-nt 5'UTR + first 29 codons
# --------------------------------------------------------------------------- #
_HBB_5UTR = "ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACC"
_HBB_CDS_START = (
    "ATGGTGCATCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCC"
)
_HBB_FRAGMENT = _HBB_5UTR + _HBB_CDS_START
_UTR_LEN = len(_HBB_5UTR)  # 50  -> c.1 is 0-based index 50
_CENTER_C_POS = 20  # c.20 = HbS site; window is centred here
_WINDOW_START = _UTR_LEN + _CENTER_C_POS - 1 - (WINDOW // 2)  # 0-based start in fragment

_CODON_TABLE = dict(
    zip(
        (a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"),
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    )
)


def _cds_to_fragment_index(c_pos: int) -> int:
    """0-based index in the fragment of CDS position ``c.<c_pos>`` (c_pos >= 1)."""
    return _UTR_LEN + c_pos - 1


def _cds_to_window_index(c_pos: int) -> int:
    """0-based index inside the 101-bp window of ``c.<c_pos>``."""
    idx = _cds_to_fragment_index(c_pos) - _WINDOW_START
    if not 0 <= idx < WINDOW:
        raise ValueError(f"c.{c_pos} lies outside the {WINDOW}-bp window")
    return idx


def _validate_reference() -> None:
    """Self-check that the typed reference agrees with the known HBB biology."""
    cds = _HBB_FRAGMENT[_UTR_LEN:]
    codon = lambda n: cds[3 * (n - 1): 3 * n]  # noqa: E731  (1-based codon, current numbering)
    checks = {
        "start codon is ATG": codon(1) == "ATG",
        "c.19-21 is GAG (Glu, legacy Glu6)": codon(7) == "GAG" and cds[18:21] == "GAG",
        "c.20 is A": cds[19] == "A",
        "c.52-54 is AAG (Lys18)": cds[51:54] == "AAG",
        "reference translates to MVHLTPEEKSAVTALWGKVNVDEVGGEA": "".join(
            _CODON_TABLE[codon(n)] for n in range(1, 29)
        ) == "MVHLTPEEKSAVTALWGKVNVDEVGGEA",
        "window length is 101": len(_HBB_FRAGMENT[_WINDOW_START:_WINDOW_START + WINDOW]) == WINDOW,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"HBB reference self-check failed: {failed}")


_validate_reference()
REFERENCE_WINDOW: str = _HBB_FRAGMENT[_WINDOW_START:_WINDOW_START + WINDOW]


@dataclass(frozen=True)
class SequenceVariant:
    """A single-nucleotide variant defined on CDS (``c.``) coordinates."""

    name: str
    hgvs_c: str
    c_pos: int
    ref: str
    alt: str
    label: int
    description: str = ""


PATHOGENIC_VARIANTS: tuple[SequenceVariant, ...] = (
    SequenceVariant("HbS", "c.20A>T", 20, "A", "T", 1, "Glu6Val (legacy); sickle haemoglobin"),
    SequenceVariant("HbC", "c.19G>A", 19, "G", "A", 1, "Glu6Lys (legacy); haemoglobin C"),
    SequenceVariant("Lys17Ter", "c.52A>T", 52, "A", "T", 1, "Lys17Ter (legacy); beta-0 thalassaemia"),
)
_PROTECTED_INDICES = frozenset(
    _cds_to_window_index(p) for p in (19, 20, 21, 52, 53, 54)
)


# --------------------------------------------------------------------------- #
# Encoding utilities
# --------------------------------------------------------------------------- #
def one_hot_encode(seq: str, length: int | None = WINDOW) -> np.ndarray:
    """One-hot encode a DNA string into a ``(4, L)`` float32 array (rows = A, C, G, T).

    ``N`` becomes an all-zero column.

    Args:
        seq: DNA string (case-insensitive; ``A C G T N`` only).
        length: Required length (``None`` disables the check).

    Raises:
        ValueError: On wrong length or characters outside ``ACGTN``.
    """
    s = seq.strip().upper()
    if length is not None and len(s) != length:
        raise ValueError(f"Sequence length must be {length}, got {len(s)}")
    invalid = sorted(set(s) - set("ACGTN"))
    if invalid:
        raise ValueError(f"Invalid DNA characters: {invalid}")
    out = np.zeros((4, len(s)), dtype=np.float32)
    for pos, base in enumerate(s):
        if base != "N":
            out[_BASE_INDEX[base], pos] = 1.0
    return out


def one_hot_batch(seqs: Sequence[str], length: int | None = WINDOW) -> np.ndarray:
    """Encode many sequences into ``(n, 4, L)``."""
    if len(seqs) == 0:
        return np.zeros((0, 4, length or WINDOW), dtype=np.float32)
    return np.stack([one_hot_encode(s, length) for s in seqs])


def encode_pair(ref_seq: str, alt_seq: str, length: int | None = WINDOW) -> np.ndarray:
    """Encode a (ref, alt) window pair into ``(12, L)`` float32 channels.

    Channels ``0..3`` are one-hot ``ref_seq`` (A,C,G,T), channels ``4..7`` are
    one-hot ``alt_seq``, and channels ``8..11`` are the difference ``alt - ref``.
    """
    ref_oh = one_hot_encode(ref_seq, length)
    alt_oh = one_hot_encode(alt_seq, length)
    if ref_oh.shape != alt_oh.shape:
        raise ValueError(f"ref/alt length mismatch: {ref_oh.shape[1]} vs {alt_oh.shape[1]}")
    diff = alt_oh - ref_oh
    return np.concatenate([ref_oh, alt_oh, diff], axis=0)


def encode_pair_batch(
    ref_seqs: Sequence[str], alt_seqs: Sequence[str], length: int | None = WINDOW
) -> np.ndarray:
    """Encode parallel sequences of ``ref_seqs`` and ``alt_seqs`` into ``(n, 12, L)``."""
    if len(ref_seqs) != len(alt_seqs):
        raise ValueError(f"ref_seqs ({len(ref_seqs)}) and alt_seqs ({len(alt_seqs)}) length mismatch")
    if len(alt_seqs) == 0:
        return np.zeros((0, IN_CHANNELS, length or WINDOW), dtype=np.float32)
    return np.stack([encode_pair(r, a, length) for r, a in zip(ref_seqs, alt_seqs)])


def reverse_complement(seq: str) -> str:
    """Reverse complement of a DNA string (``ACGTN``, either case)."""
    return seq.translate(_COMP)[::-1]


def apply_variant(window: str, variant: SequenceVariant) -> str:
    """Introduce ``variant`` into a 101-bp reference-coordinate window.

    Raises:
        ValueError: If the reference base at the site differs from ``variant.ref``.
    """
    idx = _cds_to_window_index(variant.c_pos)
    if window[idx] != variant.ref:
        raise ValueError(
            f"{variant.hgvs_c}: expected reference {variant.ref} at window index {idx}, found {window[idx]}"
        )
    return window[:idx] + variant.alt + window[idx + 1:]


def hbb_window(allele: str = "A") -> str:
    """101-bp HBB window for allele ``"A"`` (normal), ``"S"`` (HbS) or ``"C"`` (HbC)."""
    mapping = {"A": None, "S": PATHOGENIC_VARIANTS[0], "C": PATHOGENIC_VARIANTS[1]}
    if allele not in mapping:
        raise ValueError(f"allele must be one of {sorted(mapping)}, got {allele!r}")
    variant = mapping[allele]
    return REFERENCE_WINDOW if variant is None else apply_variant(REFERENCE_WINDOW, variant)


def enumerate_synonymous_variants() -> list[SequenceVariant]:
    """All single-base *synonymous* changes in complete codons 1-23 inside the window."""
    cds = _HBB_FRAGMENT[_UTR_LEN:]
    out: list[SequenceVariant] = []
    for codon_no in range(2, 24):  # skip the start codon (ATG changes are never synonymous)
        start = 3 * (codon_no - 1)
        codon = cds[start:start + 3]
        for offset in range(3):
            for alt in BASES:
                if alt == codon[offset]:
                    continue
                new = codon[:offset] + alt + codon[offset + 1:]
                if _CODON_TABLE[new] == _CODON_TABLE[codon]:
                    c_pos = start + offset + 1
                    out.append(SequenceVariant(
                        f"SYN_c.{c_pos}{codon[offset]}>{alt}", f"c.{c_pos}{codon[offset]}>{alt}",
                        c_pos, codon[offset], alt, 0, "synonymous (benign by construction)"))
    return out


# --------------------------------------------------------------------------- #
# Synthetic dataset
# --------------------------------------------------------------------------- #
def _add_background_noise(rng: np.random.Generator, seq: str, rate: float) -> str:
    chars = list(seq)
    candidates = [i for i in range(len(chars)) if i not in _PROTECTED_INDICES]
    n_mut = int(rng.binomial(len(candidates), rate))
    for i in rng.choice(candidates, size=n_mut, replace=False):
        chars[i] = str(rng.choice([b for b in BASES if b != chars[i]]))
    return "".join(chars)


@dataclass
class SequenceDataset:
    """Train/validation/test arrays (``X`` is ``(n, 12, 101)``) with group names."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    groups_test: np.ndarray
    X_holdout: np.ndarray | None = None
    y_holdout: np.ndarray | None = None
    holdout_variant: str | None = None
    sequences: dict[str, list[str]] = field(default_factory=dict, repr=False)
    positions_train: np.ndarray | None = None
    positions_val: np.ndarray | None = None
    positions_test: np.ndarray | None = None
    seqs_train: list[str] | None = None
    seqs_test: list[str] | None = None
    holdout_records: list[dict[str, Any]] | None = None


def build_dataset(
    n_samples: int = 6000,
    seed: int = 42,
    noise_rate: float = 0.03,
    holdout_variant: str | None = None,
) -> SequenceDataset:
    """Build the synthetic window dataset and a stratified 70/15/15 split.

    Args:
        n_samples: Total windows (>= 300); half pathogenic, half not.
        seed: RNG seed.
        noise_rate: Per-position background substitution probability (0-0.3).
        holdout_variant: If one of ``HbS``/``HbC``/``Lys17Ter``, *all* its windows are
            excluded from train/val and returned separately, to measure how the
            CNN behaves on a pathogenic variant it has never seen.

    Raises:
        ValueError: On invalid arguments.
    """
    from sklearn.model_selection import train_test_split

    if n_samples < 300:
        raise ValueError("n_samples must be >= 300")
    if not 0.0 <= noise_rate <= 0.3:
        raise ValueError("noise_rate must be in [0, 0.3]")
    names = [v.name for v in PATHOGENIC_VARIANTS]
    if holdout_variant is not None and holdout_variant not in names:
        raise ValueError(f"holdout_variant must be one of {names}")

    rng = np.random.default_rng(seed)
    synonymous = enumerate_synonymous_variants()
    ref_seqs: list[str] = []
    seqs: list[str] = []
    labels: list[int] = []
    groups: list[str] = []
    n_pos = n_samples // 2
    for i in range(n_pos):
        v = PATHOGENIC_VARIANTS[i % len(PATHOGENIC_VARIANTS)]
        alt_seq = _add_background_noise(rng, apply_variant(REFERENCE_WINDOW, v), noise_rate)
        idx_v = _cds_to_window_index(v.c_pos)
        ref_seqs.append(alt_seq[:idx_v] + v.ref + alt_seq[idx_v + 1:])
        seqs.append(alt_seq)
        labels.append(1)
        groups.append(v.name)
    for i in range(n_samples - n_pos):
        if i % 5 < 3:  # 60 % wild type
            wt_seq = _add_background_noise(rng, REFERENCE_WINDOW, noise_rate)
            ref_seqs.append(wt_seq)
            seqs.append(wt_seq)
            groups.append("WT")
        else:  # 40 % synonymous
            v = synonymous[int(rng.integers(len(synonymous)))]
            alt_seq = _add_background_noise(rng, apply_variant(REFERENCE_WINDOW, v), noise_rate)
            idx_v = _cds_to_window_index(v.c_pos)
            ref_seqs.append(alt_seq[:idx_v] + v.ref + alt_seq[idx_v + 1:])
            seqs.append(alt_seq)
            groups.append("SYN")
        labels.append(0)

    y = np.array(labels, dtype=np.float32)
    g = np.array(groups)
    X = encode_pair_batch(ref_seqs, seqs)
    held = g == holdout_variant if holdout_variant else np.zeros(len(g), dtype=bool)
    idx = np.flatnonzero(~held)
    tr, rest = train_test_split(idx, test_size=0.30, random_state=seed, stratify=g[idx])
    va, te = train_test_split(rest, test_size=0.50, random_state=seed, stratify=g[rest])
    return SequenceDataset(
        X[tr], y[tr], X[va], y[va], X[te], y[te], g[te],
        X_holdout=X[held] if held.any() else None,
        y_holdout=y[held] if held.any() else None,
        holdout_variant=holdout_variant,
        sequences={"all": seqs},
    )


# --------------------------------------------------------------------------- #
# Real ClinVar + Ensembl dataset (leak-proof 200-bp block split)
# --------------------------------------------------------------------------- #
_DEFAULT_REAL_WINDOWS_CSV = PROJECT_ROOT / "data" / "raw" / "ensembl_hbb_sequence_windows.csv"
_HOLDOUT_POSITIONS = frozenset({5227002, 5227003})  # rs334 (c.20A>T) & rs33930165 (c.19G>A)


def _assign_blocks_stratified(
    blocks: list[int],
    block_stats: dict[int, tuple[int, int]],
    seed: int = 42,
) -> dict[int, str]:
    """Assign 200-bp genomic blocks wholly to train (~70%), val (~15%), or test (~15%).

    Ensures both pathogenic and benign variants appear in every split and no
    genomic position ever crosses split boundaries.
    """
    rng = np.random.default_rng(seed)
    pos_blocks = [b for b in blocks if block_stats[b][1] > 0]
    neg_only_blocks = [b for b in blocks if block_stats[b][1] == 0]
    rng.shuffle(pos_blocks)
    rng.shuffle(neg_only_blocks)

    # Sort positive-containing blocks by total size descending for balanced greedy assignment
    pos_blocks.sort(key=lambda b: (block_stats[b][1], block_stats[b][0]), reverse=True)
    if len(pos_blocks) < 3:
        raise ValueError(
            f"Need at least 3 genomic blocks with pathogenic variants for train/val/test, got {len(pos_blocks)}"
        )

    split_names = ("train", "val", "test")
    target_frac = {"train": 0.70, "val": 0.15, "test": 0.15}
    total_pos = sum(block_stats[b][1] for b in blocks)
    total_all = sum(block_stats[b][0] for b in blocks)

    assigned: dict[int, str] = {}
    cur_all = {"train": 0, "val": 0, "test": 0}
    cur_pos = {"train": 0, "val": 0, "test": 0}

    # Seed val and test with one pathogenic block each first so neither is empty of positives
    assigned[pos_blocks[0]] = "train"
    cur_all["train"] += block_stats[pos_blocks[0]][0]
    cur_pos["train"] += block_stats[pos_blocks[0]][1]

    assigned[pos_blocks[1]] = "test"
    cur_all["test"] += block_stats[pos_blocks[1]][0]
    cur_pos["test"] += block_stats[pos_blocks[1]][1]

    assigned[pos_blocks[2]] = "val"
    cur_all["val"] += block_stats[pos_blocks[2]][0]
    cur_pos["val"] += block_stats[pos_blocks[2]][1]

    for b in pos_blocks[3:] + neg_only_blocks:
        best_split = min(
            split_names,
            key=lambda sp: (cur_all[sp] / max(1, total_all)) - target_frac[sp],
        )
        assigned[b] = best_split
        cur_all[best_split] += block_stats[b][0]
        cur_pos[best_split] += block_stats[b][1]

    return assigned


def build_real_dataset(
    windows_csv: Path | str = _DEFAULT_REAL_WINDOWS_CSV,
    *,
    block_size: int = 200,
    seed: int = 42,
    include_ref_negatives: bool = True,
    holdout_sickle_hbc: bool = True,
) -> SequenceDataset:
    """Load real 101-bp Ensembl/ClinVar windows with a leak-proof genomic block split.

    Args:
        windows_csv: Path to ``ensembl_hbb_sequence_windows.csv``.
        block_size: Genomic block width in bp (default 200).
        seed: RNG seed for block shuffling.
        include_ref_negatives: If True, add unique ``ref_window`` (label 0) per
            training position as extra negative examples.
        holdout_sickle_hbc: If True, exclude ``chr11:5227002`` (rs334 / HbS) and
            ``chr11:5227003`` (rs33930165 / HbC) from train/val/test so they can
            be evaluated completely unseen.
    """
    csv_path = Path(windows_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Real sequence windows CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))
    if not raw_rows:
        raise ValueError(f"Empty CSV: {csv_path}")

    holdout_records: list[dict[str, Any]] = []
    kept_rows: list[dict[str, Any]] = []

    for r in raw_rows:
        pos = int(r["pos"])
        lbl_str = r["label"].strip().lower()
        y_val = 1 if lbl_str in ("1", "pathogenic") else 0
        rec = {
            "rsid": r["rsid"],
            "chrom": r["chrom"],
            "pos": pos,
            "ref_window": r["ref_window"].strip().upper(),
            "alt_window": r["alt_window"].strip().upper(),
            "label": y_val,
            "label_name": r["label"],
        }
        if holdout_sickle_hbc and pos in _HOLDOUT_POSITIONS:
            holdout_records.append(rec)
        else:
            kept_rows.append(rec)

    block_stats: dict[int, list[int]] = {}
    for rec in kept_rows:
        b = rec["pos"] // block_size
        if b not in block_stats:
            block_stats[b] = [0, 0]
        block_stats[b][0] += 1
        block_stats[b][1] += rec["label"]

    block_map = _assign_blocks_stratified(
        sorted(block_stats.keys()),
        {b: (v[0], v[1]) for b, v in block_stats.items()},
        seed=seed,
    )

    split_ref_seqs: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_seqs: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_labels: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_pos: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_groups: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    seen_train_ref_pos: set[int] = set()

    for rec in kept_rows:
        sp = block_map[rec["pos"] // block_size]
        split_ref_seqs[sp].append(rec["ref_window"])
        split_seqs[sp].append(rec["alt_window"])
        split_labels[sp].append(rec["label"])
        split_pos[sp].append(rec["pos"])
        split_groups[sp].append(rec["label_name"])

        if include_ref_negatives and sp == "train" and rec["pos"] not in seen_train_ref_pos:
            seen_train_ref_pos.add(rec["pos"])
            split_ref_seqs["train"].append(rec["ref_window"])
            split_seqs["train"].append(rec["ref_window"])
            split_labels["train"].append(0)
            split_pos["train"].append(rec["pos"])
            split_groups["train"].append("RefNegative")

    # Verify zero position overlap between any two splits
    pos_sets = {sp: set(split_pos[sp]) for sp in ("train", "val", "test")}
    if pos_sets["train"] & pos_sets["val"] or pos_sets["train"] & pos_sets["test"] or pos_sets["val"] & pos_sets["test"]:
        raise AssertionError("Leakage detected: position appears in multiple splits!")

    return SequenceDataset(
        X_train=encode_pair_batch(split_ref_seqs["train"], split_seqs["train"]),
        y_train=np.array(split_labels["train"], dtype=np.float32),
        X_val=encode_pair_batch(split_ref_seqs["val"], split_seqs["val"]),
        y_val=np.array(split_labels["val"], dtype=np.float32),
        X_test=encode_pair_batch(split_ref_seqs["test"], split_seqs["test"]),
        y_test=np.array(split_labels["test"], dtype=np.float32),
        groups_test=np.array(split_groups["test"]),
        X_holdout=(
            encode_pair_batch(
                [r["ref_window"] for r in holdout_records],
                [r["alt_window"] for r in holdout_records],
            )
            if holdout_records
            else None
        ),
        y_holdout=np.array([r["label"] for r in holdout_records], dtype=np.float32) if holdout_records else None,
        holdout_variant="HbS_c.20A>T_&_HbC_c.19G>A" if holdout_records else None,
        positions_train=np.array(split_pos["train"], dtype=int),
        positions_val=np.array(split_pos["val"], dtype=int),
        positions_test=np.array(split_pos["test"], dtype=int),
        seqs_train=split_seqs["train"],
        seqs_test=split_seqs["test"],
        holdout_records=holdout_records if holdout_records else None,
    )


def evaluate_binary_classifier(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, MCC, balanced accuracy, and confusion matrix."""
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        matthews_corrcoef,
        roc_auc_score,
    )

    yt = y_true.astype(int)
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(yt, proba)),
        "pr_auc": float(average_precision_score(yt, proba)),
        "mcc": float(matthews_corrcoef(yt, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, preds)),
        "confusion_matrix": confusion_matrix(yt, preds, labels=[0, 1]).tolist(),
    }


def _kmer_matrix(seqs: Sequence[str], k: int = 3, center_slice: slice = slice(35, 66)) -> np.ndarray:
    """Count k-mers in the central window around the variant."""
    from itertools import product

    kmers = ["".join(p) for p in product(BASES, repeat=k)]
    idx_map = {km: i for i, km in enumerate(kmers)}
    mat = np.zeros((len(seqs), len(kmers)), dtype=np.float32)
    for row_i, seq in enumerate(seqs):
        sub = seq[center_slice].upper()
        for j in range(len(sub) - k + 1):
            km = sub[j : j + k]
            if km in idx_map:
                mat[row_i, idx_map[km]] += 1.0
    return mat


def train_kmer_baseline(ds: SequenceDataset, k: int = 3, seed: int = 42) -> dict[str, Any]:
    """Logistic regression baseline on k-mer counts around the variant."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    assert ds.seqs_train is not None and ds.seqs_test is not None
    X_tr = _kmer_matrix(ds.seqs_train, k=k)
    X_te = _kmer_matrix(ds.seqs_test, k=k)
    scaler = StandardScaler()
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(scaler.fit_transform(X_tr), ds.y_train.astype(int))
    proba = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return evaluate_binary_classifier(ds.y_test, proba)


def train_position_baseline(ds: SequenceDataset, seed: int = 42) -> dict[str, Any]:
    """Position-only logistic regression baseline (using genomic coordinate alone)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    assert ds.positions_train is not None and ds.positions_test is not None
    X_tr = ds.positions_train.reshape(-1, 1).astype(float)
    X_te = ds.positions_test.reshape(-1, 1).astype(float)
    scaler = StandardScaler()
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(scaler.fit_transform(X_tr), ds.y_train.astype(int))
    proba = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return evaluate_binary_classifier(ds.y_test, proba)


def plot_ism_heatmap(scorer: "SequenceScorer", seq: str, out_path: Path) -> Path:  # pragma: no cover
    """Save an in-silico-mutagenesis (ISM) heatmap for a 101-bp sequence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    delta = scorer.in_silico_mutagenesis(seq)  # (101, 4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 3.2))
    vmax = float(max(0.05, np.max(np.abs(delta))))
    im = ax.imshow(delta.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(4))
    ax.set_yticklabels(list(BASES))
    ax.set_xlabel("Window position (0..100; 50 = centre c.20A)")
    ax.set_ylabel("Mutant base")
    ax.set_title("HBB 1D-CNN In-Silico Mutagenesis (score_mutant - score_ref)")
    fig.colorbar(im, ax=ax, label="Delta pathogenicity prob")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# CNN
# --------------------------------------------------------------------------- #
def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for the CNN module. Install it with `pip install torch` "
            "(see requirements.txt). Encoding and dataset utilities work without it."
        )


if TORCH_AVAILABLE:  # pragma: no cover - needs torch

    class HBBVariantCNN(nn.Module):
        """Lightweight 1D-CNN: three conv blocks -> global max-pool -> MLP -> 1 logit.

        Input ``(batch, 12, 101)`` ref/alt/diff DNA channels; output ``(batch,)`` logits.
        Global max-pooling makes the network a learned *motif detector*.
        """

        def __init__(self, dropout: float = 0.3) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(12, 32, kernel_size=9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.classifier(self.features(x)).squeeze(-1)

else:

    class HBBVariantCNN:  # type: ignore[no-redef]
        """Placeholder that raises a clear error when PyTorch is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def _predict_proba(model: Any, X: np.ndarray, device: Any, batch_size: int = 512) -> np.ndarray:  # pragma: no cover
    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_cnn(
    ds: SequenceDataset,
    *,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 5,
    seed: int = 42,
    device: str | None = None,
    use_class_weights: bool = False,
) -> tuple[Any, dict[str, Any]]:  # pragma: no cover - needs torch
    """Train the CNN with Adam + early stopping on validation loss."""
    _require_torch()
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = HBBVariantCNN().to(dev)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    if use_class_weights:
        n_pos = float((ds.y_train == 1).sum())
        n_neg = float((ds.y_train == 0).sum())
        pos_w = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32, device=dev)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    else:
        loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(ds.X_train), torch.from_numpy(ds.y_train)),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    x_val = torch.from_numpy(ds.X_val).to(dev)
    y_val = torch.from_numpy(ds.y_val).to(dev)

    best_loss, best_state, bad_epochs = float("inf"), copy.deepcopy(model.state_dict()), 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimiser.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimiser.step()
            running += float(loss.item()) * len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val).item())
        history.append({"epoch": epoch, "train_loss": running / len(ds.X_train), "val_loss": val_loss})
        logger.info("epoch %02d  train %.4f  val %.4f", epoch, history[-1]["train_loss"], val_loss)
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("early stopping at epoch %d", epoch)
                break
    model.load_state_dict(best_state)

    proba = _predict_proba(model, ds.X_test, dev)
    y_test = ds.y_test.astype(int)
    eval_metrics = evaluate_binary_classifier(y_test, proba)
    metrics: dict[str, Any] = {
        "history": history,
        "best_val_loss": best_loss,
        "test_roc_auc": eval_metrics["roc_auc"],
        "test_pr_auc": eval_metrics["pr_auc"],
        "test_mcc": eval_metrics["mcc"],
        "test_balanced_accuracy": eval_metrics["balanced_accuracy"],
        "test_confusion_matrix": eval_metrics["confusion_matrix"],
        "test_accuracy": float(accuracy_score(y_test, proba >= 0.5)),
        "mean_score_by_group": {str(g): float(proba[ds.groups_test == g].mean()) for g in np.unique(ds.groups_test)},
    }
    if ds.X_holdout is not None:
        hp = _predict_proba(model, ds.X_holdout, dev)
        metrics["holdout_variant"] = ds.holdout_variant
        metrics["holdout_detection_rate"] = float((hp >= 0.5).mean())
        metrics["holdout_mean_score"] = float(hp.mean())
    return model, metrics


def save_cnn(model: Any, path: Path, metrics: dict[str, Any]) -> Path:  # pragma: no cover - needs torch
    """Save weights + config + metrics (JSON-safe primitives, loadable with ``weights_only=True``)."""
    _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_metrics = json.loads(json.dumps(metrics, default=float))
    torch.save(
        {
            "state_dict": model.state_dict(),
            "window": WINDOW,
            "in_channels": IN_CHANNELS,
            "metrics": safe_metrics,
        },
        path,
    )
    return path


class SequenceScorer:  # pragma: no cover - needs torch
    """Inference wrapper: pathogenicity scores and in-silico mutagenesis."""

    def __init__(self, model: Any, device: str = "cpu") -> None:
        _require_torch()
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu") -> "SequenceScorer":
        """Load a checkpoint written by :func:`save_cnn`.

        Raises:
            FileNotFoundError: If the checkpoint does not exist.
        """
        _require_torch()
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"CNN checkpoint not found: {p} (train it first).")
        ckpt = torch.load(p, map_location=device, weights_only=True)
        model = HBBVariantCNN()
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, device)

    def score(
        self, seqs: str | Sequence[str], ref_seqs: str | Sequence[str] | None = None
    ) -> np.ndarray:
        """Probability of pathogenicity for one or many 101-bp windows."""
        batch = [seqs] if isinstance(seqs, str) else list(seqs)
        if ref_seqs is None:
            refs = [REFERENCE_WINDOW] * len(batch)
        elif isinstance(ref_seqs, str):
            refs = [ref_seqs] * len(batch)
        else:
            refs = list(ref_seqs)
        return _predict_proba(self.model, encode_pair_batch(refs, batch), self.device)

    def score_hbb_allele(self, allele: str) -> float:
        """Score the clean HBB window for allele ``A``, ``S`` or ``C``."""
        return float(self.score(hbb_window(allele), REFERENCE_WINDOW)[0])

    def in_silico_mutagenesis(self, seq: str, ref_seq: str | None = None) -> np.ndarray:
        """Score change for every single-base substitution.

        Returns:
            Array ``(101, 4)`` (columns A,C,G,T) of ``score(mutant) - score(seq)``;
            entries for the existing base are 0. Large negative values mark positions
            whose current base is important for a high score.
        """
        ref = ref_seq or seq
        base = self.score(seq, ref)[0]
        mutants, coords = [], []
        for i, cur in enumerate(seq.upper()):
            for j, alt in enumerate(BASES):
                if alt != cur:
                    mutants.append(seq[:i] + alt + seq[i + 1:])
                    coords.append((i, j))
        scores = self.score(mutants, [ref] * len(mutants))
        delta = np.zeros((len(seq), 4), dtype=np.float32)
        for (i, j), s in zip(coords, scores):
            delta[i, j] = s - base
        return delta


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - needs torch
    """Train and save the CNN. Returns a process exit code."""
    p = argparse.ArgumentParser(description="Train the HBB 101-bp 1D-CNN.")
    p.add_argument("--real", action="store_true", help="Train on real ClinVar/Ensembl HBB windows.")
    p.add_argument("--windows-csv", type=Path, default=_DEFAULT_REAL_WINDOWS_CSV)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=0.03)
    p.add_argument("--holdout-variant", choices=[v.name for v in PATHOGENIC_VARIANTS], default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--ism-out", type=Path, default=REPORTS_DIR / "cnn_ism_real.png")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not TORCH_AVAILABLE:
        logger.error("PyTorch is not installed; run `pip install torch`.")
        return 3

    if args.real:
        out_path = args.out or (MODELS_DIR / "hbb_cnn_real.pt")
        ds = build_real_dataset(args.windows_csv, seed=args.seed, holdout_sickle_hbc=True)
        model, metrics = train_cnn(ds, epochs=args.epochs, seed=args.seed, patience=8, use_class_weights=True)
        kmer_res = train_kmer_baseline(ds, k=3, seed=args.seed)
        pos_res = train_position_baseline(ds, seed=args.seed)
        metrics["baseline_kmer_3"] = kmer_res
        metrics["baseline_position_only"] = pos_res
        save_cnn(model, out_path, metrics)
        scorer = SequenceScorer(model)
        plot_ism_heatmap(scorer, hbb_window("A"), args.ism_out)
        print("\n=== REAL ClinVar/Ensembl HBB CNN Results (200-bp block split) ===")
        print(f"Train={len(ds.y_train)} (pos={int(ds.y_train.sum())}), Val={len(ds.y_val)} (pos={int(ds.y_val.sum())}), Test={len(ds.y_test)} (pos={int(ds.y_test.sum())})")
        print(f"CNN       : ROC-AUC={metrics['test_roc_auc']:.4f} | PR-AUC={metrics['test_pr_auc']:.4f} | MCC={metrics['test_mcc']:.4f} | BalAcc={metrics['test_balanced_accuracy']:.4f} | CM={metrics['test_confusion_matrix']}")
        print(f"3-mer LR  : ROC-AUC={kmer_res['roc_auc']:.4f} | PR-AUC={kmer_res['pr_auc']:.4f} | MCC={kmer_res['mcc']:.4f} | BalAcc={kmer_res['balanced_accuracy']:.4f} | CM={kmer_res['confusion_matrix']}")
        print(f"Pos-only  : ROC-AUC={pos_res['roc_auc']:.4f} | PR-AUC={pos_res['pr_auc']:.4f} | MCC={pos_res['mcc']:.4f} | BalAcc={pos_res['balanced_accuracy']:.4f} | CM={pos_res['confusion_matrix']}")
        if ds.holdout_records:
            print("\n=== Unseen Holdout Variants (c.20A>T & c.19G>A) ===")
            hp = scorer.score(
                [r["alt_window"] for r in ds.holdout_records],
                ref_seqs=[r["ref_window"] for r in ds.holdout_records],
            )
            for rec, score_val in zip(ds.holdout_records, hp):
                print(f"  {rec['rsid']} pos={rec['pos']} label={rec['label_name']} -> score={score_val:.4f}")
        print("\n=== score_hbb_allele (A / S / C) ===")
        for allele in "ASC":
            print(f"  allele {allele}: {scorer.score_hbb_allele(allele):.4f}")
        print(f"\nSaved ISM heatmap -> {args.ism_out}")
        return 0

    out_path = args.out or (MODELS_DIR / "hbb_cnn.pt")
    ds = build_dataset(args.n, args.seed, args.noise, args.holdout_variant)
    model, metrics = train_cnn(ds, epochs=args.epochs, seed=args.seed)
    save_cnn(model, out_path, metrics)
    scorer = SequenceScorer(model)
    for allele in "ASC":
        logger.info("window score HbH allele %s: %.3f", allele, scorer.score_hbb_allele(allele))
    summary = {k: v for k, v in metrics.items() if k != "history"}
    logger.info("test metrics: %s", json.dumps(summary, indent=2))
    logger.info(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
