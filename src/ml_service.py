"""Clinical AI/ML inference service wrapping the trained XGBoost bundle and 12-ch HBB CNN.

Strictly separates experimental ML predictions from laboratory-confirmed genotypes,
ACMG variant interpretations, Mendelian inheritance probabilities, and fetal diagnosis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .config import MODELS_DIR, PANEL_RSIDS, REPORTS_DIR, SEVERITY_LABELS
from .train_model import (
    DataValidationError,
    ModelBundle,
    build_feature_row,
    explain_patient,
    load_bundle,
    plot_patient_waterfall,
    predict_patient,
)

DEFAULT_XGB_BUNDLE_PATH = MODELS_DIR / "severity_bundle.joblib"
DEFAULT_CNN_PATH = MODELS_DIR / "hbb_cnn_real.pt"
DEFAULT_METRICS_PATH = REPORTS_DIR / "metrics.json"


def load_tabular_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any] | None:
    """Load saved cross-validation and calibration metrics from ``reports/metrics.json``."""
    if not metrics_path.is_file():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def check_tabular_ood_warnings(labs: Mapping[str, float]) -> list[str]:
    """Flag lab values outside typical training cohort ranges."""
    warnings: list[str] = []
    checks = {
        "HbF_pct": (0.0, 40.0, "%"),
        "Hb_gdl": (3.5, 19.0, "g/dL"),
        "MCV_fl": (50.0, 120.0, "fL"),
        "retic_pct": (0.1, 35.0, "%"),
    }
    for key, (lo, hi, unit) in checks.items():
        val = labs.get(key)
        if val is not None and not (lo <= float(val) <= hi):
            warnings.append(
                f"{key}={float(val):g} {unit} is outside typical cohort range ({lo:g}-{hi:g} {unit}); "
                "treat ML probability estimate with extra caution."
            )
    return warnings


def run_xgboost_severity_inference(
    dosages: Mapping[str, int | None],
    labs: Mapping[str, float],
    *,
    bundle_path: Path = DEFAULT_XGB_BUNDLE_PATH,
    shap_out_path: Path | None = None,
) -> dict[str, Any]:
    """Run validated inference + SHAP explanation using ``severity_bundle.joblib``.

    Raises:
        FileNotFoundError: If the trained model bundle is missing.
        DataValidationError: If required panel dosages or lab values are invalid/missing.
    """
    bundle: ModelBundle = load_bundle(bundle_path)
    missing_loci = [r for r in PANEL_RSIDS if dosages.get(r) is None]
    if missing_loci:
        raise DataValidationError(
            f"Missing or QC-failed genotypes for {', '.join(missing_loci)}; "
            "XGBoost requires all 5 panel SNPs."
        )

    ood_warnings = check_tabular_ood_warnings(labs)
    prediction = predict_patient(bundle, dosages, labs)

    shap_result: dict[str, Any] | None = None
    shap_plot_saved: str | None = None
    try:
        row = build_feature_row(dosages, labs)
        target_cls = prediction["final_class"] if prediction["final_class"] is not None else prediction["ml_class"]
        shap_result = explain_patient(bundle, row, target_class=target_cls)
        if shap_out_path is not None:
            plot_patient_waterfall(shap_result, shap_out_path)
            shap_plot_saved = str(shap_out_path)
    except Exception as exc:  # noqa: BLE001
        shap_result = {"error": str(exc)}

    calibration_method = (
        getattr(bundle, "calibration_method", None)
        or (bundle.metadata or {}).get("calibration_method")
        or getattr(bundle.calibrated_model, "method", None)
        or ("calibrated" if bundle.calibrated_model is not None else "unknown")
    )

    return {
        "model_type": "tabular_severity_classifier",
        "model_version": f"{bundle.backend} (calibrated={calibration_method})",
        "bundle_path": str(bundle_path),
        "experimental_notice": (
            "Model-based severity-class estimate generated from genetic modifier dosages and haematology "
            "biomarkers. Supports clinical risk stratification only; does not establish a clinical diagnosis "
            "or prenatal fetal genotype."
        ),
        "ood_warnings": ood_warnings,
        "prediction": prediction,
        "predicted_label": SEVERITY_LABELS.get(
            prediction["final_class"] if prediction["final_class"] is not None else prediction["ml_class"],
            "Unknown",
        ),
        "shap": shap_result,
        "shap_plot_path": shap_plot_saved,
    }


def run_hbb_cnn_inference(
    alt_seq: str,
    ref_seq: str | None = None,
    *,
    cnn_path: Path = DEFAULT_CNN_PATH,
) -> dict[str, Any]:
    """Run validated 12-channel 1D-CNN sequence scoring using ``hbb_cnn_real.pt``.

    Raises:
        FileNotFoundError: If the CNN checkpoint is missing.
        ImportError: If PyTorch is unavailable.
        ValueError: If sequence length != 101 or characters are outside ACGTN.
    """
    import torch
    from .sequence_encoder import REFERENCE_WINDOW, SequenceScorer, WINDOW, one_hot_encode

    ref_used = (ref_seq or REFERENCE_WINDOW).strip().upper()
    alt_used = alt_seq.strip().upper()
    # Validate both sequences cleanly via one_hot_encode
    one_hot_encode(ref_used, WINDOW)
    one_hot_encode(alt_used, WINDOW)

    ckpt = torch.load(cnn_path, map_location="cpu", weights_only=True)
    scorer = SequenceScorer.load(cnn_path, device="cpu")
    score = float(scorer.score(alt_used, ref_used)[0])

    diffs = [
        {"window_index_0based": i, "ref_base": r, "alt_base": a}
        for i, (r, a) in enumerate(zip(ref_used, alt_used))
        if r != a
    ]
    ckpt_metrics = ckpt.get("metrics", {})
    return {
        "model_type": "hbb_sequence_cnn",
        "model_version": f"HBBVariantCNN-{ckpt.get('in_channels', 12)}ch-window{ckpt.get('window', WINDOW)}",
        "checkpoint_path": str(cnn_path),
        "in_channels": int(ckpt.get("in_channels", 12)),
        "window_length": int(ckpt.get("window", WINDOW)),
        "pathogenicity_score": round(score, 6),
        "n_differences_vs_ref": len(diffs),
        "differences": diffs,
        "ref_window": ref_used,
        "alt_window": alt_used,
        "validation_summary": {
            "test_roc_auc": ckpt_metrics.get("test_roc_auc"),
            "test_pr_auc": ckpt_metrics.get("test_pr_auc"),
            "test_mcc": ckpt_metrics.get("test_mcc"),
            "test_balanced_accuracy": ckpt_metrics.get("test_balanced_accuracy"),
            "test_confusion_matrix": ckpt_metrics.get("test_confusion_matrix"),
        },
        "experimental_notice": (
            "Model-based deep-learning sequence assessment (12-channel HBB CNN; internal benchmark ROC-AUC ~0.65). "
            "Provided as supplementary sequence analysis only; cannot establish a confirmed genotype or estimate fetal risk."
        ),
    }
