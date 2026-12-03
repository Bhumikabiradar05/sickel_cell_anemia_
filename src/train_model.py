"""Tabular severity classifier: training, calibration, SHAP, and inference.

Trains a multi-class (0-3) severity classifier on :data:`config.FEATURE_COLUMNS`
(genotype dosages + lab values), evaluates it with stratified cross-validation,
calibrates its probabilities, explains it with SHAP, and wraps inference behind
the deterministic Mendelian guardrail in :mod:`src.vcf_parser` so the model can
never contradict a known HBB genotype.

Backends: XGBoost (default, ``multi:softprob``), LightGBM, or scikit-learn's
``HistGradientBoostingClassifier`` (``hgb``) as a dependency-free fallback. Only
the backend actually installed needs to be present; the others are imported
lazily.

.. warning::
   **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.** The severity label in the
   training data is itself simulated/modelled (see data_generator.py), so a
   high cross-validated AUC demonstrates that this pipeline works end to end,
   **not** that it predicts real patient outcomes.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .config import (
    COHORT_DIR,
    DISCLAIMER,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    REPORTS_DIR,
    SEVERITY_LABELS,
    TARGET_COLUMN,
)
from .model_types import CVResult, ModelBundle
from .vcf_parser import ClinicalInterpretation, GuardrailResult, apply_guardrail, interpret_genotype

logger = logging.getLogger(__name__)

Backend = Literal["xgboost", "lightgbm", "hgb"]
N_CLASSES = 4

#: Plausible physiological ranges used to validate a single patient's lab values.
LAB_RANGES: dict[str, tuple[float, float]] = {
    "HbF_pct": (0.0, 100.0),
    "Hb_gdl": (3.0, 22.0),
    "MCV_fl": (40.0, 130.0),
    "retic_pct": (0.0, 60.0),
}

assert not set(FEATURE_COLUMNS) & set(LEAKAGE_COLUMNS), (
    "FEATURE_COLUMNS and LEAKAGE_COLUMNS overlap - this would leak the label."
)


class TrainModelError(Exception):
    """Base class for errors raised by this module."""


class DataValidationError(TrainModelError):
    """The input cohort or a patient's values fail a required check."""


# --------------------------------------------------------------------------- #
# Backend construction
# --------------------------------------------------------------------------- #
def _make_estimator(backend: Backend, seed: int) -> Any:
    """Construct the raw (uncalibrated) multi-class estimator for ``backend``.

    Raises:
        ImportError: If the requested backend's package is not installed.
        ValueError: If ``backend`` is not recognised.
    """
    if backend == "xgboost":
        import xgboost as xgb

        return xgb.XGBClassifier(
            objective="multi:softprob", num_class=N_CLASSES, n_estimators=300,
            max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", eval_metric="mlogloss", random_state=seed,
        )
    if backend == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            objective="multiclass", num_class=N_CLASSES, n_estimators=300,
            max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            random_state=seed, verbosity=-1,
        )
    if backend == "hgb":
        return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, random_state=seed)
    raise ValueError(f"Unknown backend {backend!r}; choose xgboost, lightgbm or hgb")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_cohort(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load a cohort CSV and return ``(X[FEATURE_COLUMNS], y[TARGET_COLUMN])``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        DataValidationError: If a required column is missing, a feature is
            entirely non-numeric, or the target has a value outside 0-3.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cohort file not found: {p}")
    df = pd.read_csv(p)
    missing = [c for c in (*FEATURE_COLUMNS, TARGET_COLUMN) if c not in df.columns]
    if missing:
        raise DataValidationError(f"Cohort is missing required columns: {missing}")
    X = df[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise DataValidationError(f"Non-numeric or missing values in feature columns: {bad}")
    y = df[TARGET_COLUMN].to_numpy()
    bad_y = set(np.unique(y)) - {0, 1, 2, 3}
    if bad_y:
        raise DataValidationError(f"severity_class has values outside 0-3: {bad_y}")
    return X, y.astype(int)


# --------------------------------------------------------------------------- #
# Calibration quality
# --------------------------------------------------------------------------- #
def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Multi-class expected calibration error (max-probability binning, L1)."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray, n_classes: int = N_CLASSES) -> float:
    """Mean one-vs-rest Brier score across classes."""
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


# --------------------------------------------------------------------------- #
# Cross-validated evaluation
# --------------------------------------------------------------------------- #
def cross_validate_model(
    X: pd.DataFrame, y: np.ndarray, *, backend: Backend = "xgboost",
    n_splits: int = 5, calibration: str = "isotonic", seed: int = 42,
) -> CVResult:
    """Stratified k-fold CV with calibration fit *inside* each outer fold.

    For each outer fold: train the raw estimator on the training part, wrap it
    with :class:`~sklearn.calibration.CalibratedClassifierCV` (3-fold internal
    CV) fit on that same training part, and evaluate both the raw and the
    calibrated model on the held-out outer-fold rows. This keeps every test
    row's calibration untouched by its own label.

    Raises:
        ValueError: If ``n_splits`` exceeds the smallest class count.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_raw = np.zeros((len(y), N_CLASSES))
    oof_cal = np.zeros((len(y), N_CLASSES))

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
        raw = _make_estimator(backend, seed + fold)
        raw.fit(X.iloc[tr_idx], y[tr_idx])
        oof_raw[te_idx] = raw.predict_proba(X.iloc[te_idx])
        inner_cv = StratifiedKFold(n_splits=min(3, np.min(np.bincount(y[tr_idx]))), shuffle=True, random_state=seed)
        calibrated = CalibratedClassifierCV(estimator=_make_estimator(backend, seed + fold), method=calibration, cv=inner_cv)
        calibrated.fit(X.iloc[tr_idx], y[tr_idx])
        oof_cal[te_idx] = calibrated.predict_proba(X.iloc[te_idx])

    metrics = _classification_metrics(y, oof_raw, prefix="raw")
    metrics.update(_classification_metrics(y, oof_cal, prefix="calibrated"))
    metrics["backend"] = backend
    metrics["n_splits"] = n_splits
    metrics["calibration_method"] = calibration
    return CVResult(oof_raw, oof_cal, y, metrics)


def _classification_metrics(y: np.ndarray, proba: np.ndarray, prefix: str) -> dict[str, Any]:
    pred = proba.argmax(axis=1)
    present = sorted(np.unique(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        roc_macro = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(range(N_CLASSES)))
        roc_per_class = roc_auc_score(y, proba, multi_class="ovr", average=None, labels=list(range(N_CLASSES)))
    pr_per_class = [
        average_precision_score((y == c).astype(int), proba[:, c]) for c in range(N_CLASSES)
    ]
    return {
        f"{prefix}_accuracy": float(accuracy_score(y, pred)),
        f"{prefix}_macro_f1": float(f1_score(y, pred, average="macro")),
        f"{prefix}_roc_auc_macro": float(roc_macro),
        f"{prefix}_roc_auc_per_class": {str(c): float(v) for c, v in enumerate(roc_per_class)},
        f"{prefix}_pr_auc_per_class": {str(c): float(v) for c, v in enumerate(pr_per_class)},
        f"{prefix}_log_loss": float(log_loss(y, proba, labels=list(range(N_CLASSES)))),
        f"{prefix}_brier": multiclass_brier(y, proba),
        f"{prefix}_ece": expected_calibration_error(y, proba),
        f"{prefix}_confusion_matrix": confusion_matrix(y, pred, labels=list(range(N_CLASSES))).tolist(),
        f"{prefix}_classes_present_in_y": present,
    }


def guardrail_audit(X: pd.DataFrame, y: np.ndarray, oof_proba: np.ndarray) -> dict[str, Any]:
    """Apply the Mendelian guardrail to every out-of-fold prediction.

    Reconstructs a minimal genotype dict per row from ``X`` (HBB dosages are
    exact features; modifier dosages are not needed for the guardrail) and
    reports how often the guardrail overrides the raw ML class, and accuracy
    before vs after the guardrail.
    """
    ml_pred = oof_proba.argmax(axis=1)
    final_pred = np.empty_like(ml_pred)
    overridden = np.zeros(len(y), dtype=bool)
    withheld = np.zeros(len(y), dtype=bool)
    for i, (_, row) in enumerate(X.iterrows()):
        dosages = {
            "rs334": int(row["rs334_dosage"]), "rs33930165": int(row["rs33930165_dosage"]),
            "rs1427407": None, "rs766432": None, "rs9399137": None,
        }
        interp: ClinicalInterpretation = interpret_genotype(dosages)
        result: GuardrailResult = apply_guardrail(int(ml_pred[i]), interp)
        overridden[i] = result.overridden
        withheld[i] = result.withheld
        final_pred[i] = result.final_class if result.final_class is not None else ml_pred[i]
    return {
        "n_overridden": int(overridden.sum()),
        "n_withheld": int(withheld.sum()),
        "accuracy_before_guardrail": float(accuracy_score(y, ml_pred)),
        "accuracy_after_guardrail": float(accuracy_score(y, final_pred)),
    }


# --------------------------------------------------------------------------- #
# Final model bundle
# --------------------------------------------------------------------------- #
def fit_final_bundle(
    X: pd.DataFrame, y: np.ndarray, *, backend: Backend = "xgboost",
    calibration: str = "isotonic", seed: int = 42, metrics: dict[str, Any] | None = None,
) -> ModelBundle:
    """Fit the raw and calibrated model on ALL rows for deployment."""
    raw = _make_estimator(backend, seed)
    raw.fit(X, y)
    inner_cv = StratifiedKFold(n_splits=min(3, np.min(np.bincount(y))), shuffle=True, random_state=seed)
    calibrated = CalibratedClassifierCV(estimator=_make_estimator(backend, seed), method=calibration, cv=inner_cv)
    calibrated.fit(X, y)
    return ModelBundle(
        raw_model=raw, calibrated_model=calibrated, feature_columns=tuple(X.columns),
        class_labels=dict(SEVERITY_LABELS), backend=backend,
        metadata={
            "disclaimer": DISCLAIMER + " Trained on SYNTHETIC/modelled phenotype data.",
            "n_train_rows": int(len(X)), **(metrics or {}),
        },
    )


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    """Save a :class:`ModelBundle` with ``joblib``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, p)
    return p


def load_bundle(path: str | Path) -> ModelBundle:
    """Load a :class:`ModelBundle` saved by :func:`save_bundle`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model bundle not found: {p} (run `python -m src.train_model` first).")
    return joblib.load(p)


# --------------------------------------------------------------------------- #
# SHAP explainability
# --------------------------------------------------------------------------- #
def _shap_values_per_class(explainer: Any, X: pd.DataFrame) -> np.ndarray:
    """Normalise shap.TreeExplainer output to shape ``(n_samples, n_features, n_classes)``."""
    raw = explainer.shap_values(X)
    if isinstance(raw, list):  # one (n, f) array per class
        return np.stack(raw, axis=-1)
    arr = np.asarray(raw)
    if arr.ndim == 3:
        # could be (n, f, c) already, or (c, n, f)
        if arr.shape[0] == len(X):
            return arr
        return np.moveaxis(arr, 0, -1)
    raise ValueError(f"Unexpected SHAP output shape {arr.shape}")


def global_shap_summary(bundle: ModelBundle, X: pd.DataFrame, out_dir: str | Path) -> dict[str, Any]:
    """Mean |SHAP| bar chart per class, saved to ``out_dir``.

    Requires the optional ``shap`` and ``matplotlib`` packages.

    Raises:
        ImportError: If ``shap`` is not installed.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(bundle.raw_model)
    values = _shap_values_per_class(explainer, X)  # (n, f, c)
    mean_abs = np.abs(values).mean(axis=0)  # (f, c)
    paths = []
    for c in range(mean_abs.shape[1]):
        order = np.argsort(mean_abs[:, c])
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(np.array(bundle.feature_columns)[order], mean_abs[order, c])
        ax.set_xlabel("mean |SHAP value|")
        ax.set_title(f"Feature importance - class {c} ({SEVERITY_LABELS[c]})")
        fig.tight_layout()
        path = out / f"shap_class_{c}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(str(path))
    return {"mean_abs_shap": mean_abs.tolist(), "plots": paths}


def explain_patient(
    bundle: ModelBundle, feature_row: pd.Series, target_class: int | None = None,
) -> dict[str, Any]:
    """Per-patient SHAP attribution for one class (default: predicted class).

    Raises:
        ImportError: If ``shap`` is not installed.
    """
    import shap

    X_row = feature_row[list(bundle.feature_columns)].to_frame().T
    explainer = shap.TreeExplainer(bundle.raw_model)
    values = _shap_values_per_class(explainer, X_row)[0]  # (f, c)
    base = explainer.expected_value
    base = base[target_class] if isinstance(base, (list, np.ndarray)) and target_class is not None else base
    if target_class is None:
        target_class = int(bundle.raw_model.predict(X_row)[0])
    return {
        "target_class": target_class,
        "class_label": bundle.class_labels[target_class],
        "base_value": float(np.ravel(base)[min(target_class, np.ravel(base).size - 1)]) if hasattr(base, "__len__") else float(base),
        "features": {
            col: {"value": float(feature_row[col]), "shap": float(values[i, target_class])}
            for i, col in enumerate(bundle.feature_columns)
        },
    }


def plot_patient_waterfall(explanation: dict[str, Any], out_path: str | Path) -> Path:
    """Horizontal bar "waterfall-style" plot of one patient's SHAP attribution."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = sorted(explanation["features"].items(), key=lambda kv: abs(kv[1]["shap"]))
    names = [k for k, _ in items]
    vals = [v["shap"] for _, v in items]
    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in vals]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (push toward higher severity class ->)")
    ax.set_title(f"Patient attribution - {explanation['class_label']}")
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def validate_labs(labs: dict[str, float]) -> None:
    """Check lab values are within :data:`LAB_RANGES`.

    Raises:
        DataValidationError: If a required lab is missing or out of range.
    """
    for col, (lo, hi) in LAB_RANGES.items():
        if col not in labs:
            raise DataValidationError(f"Missing required lab value: {col}")
        v = labs[col]
        if not (lo <= v <= hi):
            raise DataValidationError(f"{col}={v} is outside the plausible range [{lo}, {hi}]")


def build_feature_row(dosages: dict[str, int | None], labs: dict[str, float]) -> pd.Series:
    """Build the single feature row :data:`config.FEATURE_COLUMNS` expects.

    Converts the three modifier SNPs' raw ALT dosages to HbF-RAISING
    (protective) dosages via :func:`config.protective_dosage`; the two HBB
    loci (rs334, rs33930165) are used as their raw ALT dosage.

    Raises:
        DataValidationError: If any of the five panel dosages is ``None``.
    """
    from .config import protective_dosage

    row: dict[str, float] = {
        "rs334_dosage": dosages.get("rs334"), "rs33930165_dosage": dosages.get("rs33930165"), **labs,
    }
    for rsid in ("rs1427407", "rs766432", "rs9399137"):
        d = dosages.get(rsid)
        if d is None or row.get("rs334_dosage") is None or row.get("rs33930165_dosage") is None:
            raise DataValidationError(
                "All five panel dosages must be known (non-None) to build model features; "
                f"got rsid={rsid} dosage={d!r}."
            )
        row[f"{rsid}_protective_dosage"] = protective_dosage(rsid, d)
    return pd.Series(row)


def predict_patient(
    bundle: ModelBundle, dosages: dict[str, int | None], labs: dict[str, float],
) -> dict[str, Any]:
    """Run one patient through calibration, the Mendelian guardrail, and explanation.

    Args:
        bundle: A fitted :class:`ModelBundle`.
        dosages: rsID -> ALT dosage (``None`` = unknown/failed QC), for all 5
            panel variants (HBB pair + 3 modifiers).
        labs: ``HbF_pct``, ``Hb_gdl``, ``MCV_fl``, ``retic_pct``.

    Returns:
        A dict with calibrated probabilities, the raw ML class, the Mendelian-
        constrained probabilities, the final class, the guardrail result, and
        the disclaimer. If HBB QC failed, ``final_class`` is ``None`` (withheld).

    Raises:
        DataValidationError: If labs are missing/out of range or a modifier
            dosage is missing (required to build the feature row).
    """
    validate_labs(labs)
    interp = interpret_genotype(dosages)
    row = build_feature_row(dosages, labs)
    X_row = row.to_frame().T[list(bundle.feature_columns)]
    proba = bundle.calibrated_model.predict_proba(X_row)[0]
    ml_class = int(np.argmax(proba))

    guard = apply_guardrail(ml_class, interp)
    constrained = proba.copy()
    if guard.expected_range is not None:
        lo, hi = guard.expected_range
        mask = np.zeros(N_CLASSES, dtype=bool)
        mask[lo : hi + 1] = True
        constrained = np.where(mask, constrained, 0.0)
        total = constrained.sum()
        constrained = constrained / total if total > 0 else proba

    return {
        "calibrated_probabilities": {str(c): float(p) for c, p in enumerate(proba)},
        "ml_class": ml_class,
        "mendelian_constrained_probabilities": {str(c): float(p) for c, p in enumerate(constrained)},
        "final_class": guard.final_class,
        "final_class_label": SEVERITY_LABELS.get(guard.final_class) if guard.final_class is not None else None,
        "guardrail": {
            "overridden": guard.overridden, "withheld": guard.withheld, "reason": guard.reason,
            "expected_range": guard.expected_range,
        },
        "clinical_interpretation": interp.to_dict(),
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the severity classifier.")
    p.add_argument("--cohort", type=Path, default=COHORT_DIR / "real_hybrid_cohort.csv")
    p.add_argument("--backend", choices=("xgboost", "lightgbm", "hgb"), default="xgboost")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--calibration", choices=("isotonic", "sigmoid"), default="isotonic")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=MODELS_DIR / "severity_bundle.joblib")
    p.add_argument("--skip-shap", action="store_true", help="skip SHAP plots (faster, no shap dependency)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        X, y = load_cohort(args.cohort)
    except (FileNotFoundError, DataValidationError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info("Loaded %d rows, %d features, classes=%s", len(X), X.shape[1], sorted(np.unique(y)))

    try:
        cv = cross_validate_model(X, y, backend=args.backend, n_splits=args.cv_folds, calibration=args.calibration, seed=args.seed)
    except ImportError as exc:
        logger.error("Backend %r not installed: %s", args.backend, exc)
        return 3
    guard_report = guardrail_audit(X, y, cv.oof_calibrated_proba)
    cv.metrics["guardrail_audit"] = guard_report

    bundle = fit_final_bundle(X, y, backend=args.backend, calibration=args.calibration, seed=args.seed, metrics=cv.metrics)
    out_path = save_bundle(bundle, args.out)

    metrics_path = REPORTS_DIR / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(cv.metrics, indent=2, default=str), encoding="utf-8")

    if not args.skip_shap:
        try:
            shap_summary = global_shap_summary(bundle, X, REPORTS_DIR)
            logger.info("SHAP plots: %s", shap_summary["plots"])
        except ImportError:
            logger.warning("shap not installed; skipping SHAP plots (pass --skip-shap to silence this).")

    logger.info("Saved model bundle to %s", out_path)
    logger.info("Saved metrics to %s", metrics_path)
    logger.info(
        "raw_roc_auc_macro=%.4f calibrated_roc_auc_macro=%.4f calibrated_brier=%.4f calibrated_ece=%.4f",
        cv.metrics["raw_roc_auc_macro"], cv.metrics["calibrated_roc_auc_macro"],
        cv.metrics["calibrated_brier"], cv.metrics["calibrated_ece"],
    )
    logger.info(
        "guardrail: %d/%d overridden, %d withheld, accuracy %.4f -> %.4f",
        guard_report["n_overridden"], len(y), guard_report["n_withheld"],
        guard_report["accuracy_before_guardrail"], guard_report["accuracy_after_guardrail"],
    )
    logger.info(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
