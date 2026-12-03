"""Picklable dataclasses shared by :mod:`train_model`, :mod:`api` and :mod:`app`.

These live in their own module, never executed as ``__main__``, so a
:class:`ModelBundle` saved with ``joblib`` can always be loaded again
regardless of whether it was trained via ``python -m src.train_model`` or by
importing :mod:`src.train_model` as a library (a class defined inside a module
run as ``__main__`` pickles under the name ``__main__.ClassName``, which fails
to unpickle from a different entry point).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["ModelBundle", "CVResult"]


@dataclass
class ModelBundle:
    """Everything needed to run inference, saved together with ``joblib``."""

    raw_model: Any
    calibrated_model: Any
    feature_columns: tuple[str, ...]
    class_labels: dict[int, str]
    backend: str
    metadata: dict[str, Any]


@dataclass
class CVResult:
    """Out-of-fold predictions and metrics from ``cross_validate_model``."""

    oof_raw_proba: np.ndarray
    oof_calibrated_proba: np.ndarray
    y_true: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)
