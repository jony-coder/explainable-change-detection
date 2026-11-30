"""xcd - Explainable Change Detection for multivariate time series.

Detect where a multichannel signal changes, explain which channels drive the
detector's score with feature attribution, test whether that explanation is
faithful, and describe how each channel's signal changed.
"""

from .attribution import attribute, make_baseline
from .data import CHANGE_TYPES, Case, load_csv, load_skab, make_synthetic_case
from .detector import BaseDetector, WindowStatDetector
from .diagnostics import signal_diagnostics
from .faithfulness import evaluate_ranking, precision_at_k
from .pipeline import ChangeExplanation, explain_change
from .registry import DETECTORS, make_detector, torch_available

__version__ = "0.1.0"

__all__ = [
    "BaseDetector",
    "WindowStatDetector",
    "attribute",
    "make_baseline",
    "evaluate_ranking",
    "precision_at_k",
    "signal_diagnostics",
    "explain_change",
    "DETECTORS",
    "make_detector",
    "torch_available",
    "ChangeExplanation",
    "Case",
    "CHANGE_TYPES",
    "make_synthetic_case",
    "load_csv",
    "load_skab",
]
