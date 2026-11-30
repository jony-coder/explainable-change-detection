"""Pick a detector by name, so the CLI, dashboard and benchmark share one switch."""

from __future__ import annotations

from .detector import BaseDetector, WindowStatDetector

__all__ = ["DETECTORS", "make_detector", "torch_available"]

DETECTORS = {
    "window_stat": "Window statistics (exact gradients)",
    "contrastive": "Contrastive CNN (PyTorch)",
}


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def make_detector(kind: str = "window_stat", window: int = 50, seed: int = 0, **kwargs) -> BaseDetector:
    """Create an unfitted detector.

    ``kind="window_stat"``: :class:`~xcd.detector.WindowStatDetector`.
    ``kind="contrastive"``: :class:`~xcd.torch_detector.ContrastiveDetector`
    (needs ``pip install -e ".[torch]"``).  Extra keyword arguments go to the
    detector's constructor (e.g. ``aggregation="mean"`` or ``epochs=30``).
    """
    if kind == "window_stat":
        return WindowStatDetector(window=window, seed=seed, **kwargs)
    if kind == "contrastive":
        from .torch_detector import ContrastiveDetector

        return ContrastiveDetector(window=window, seed=seed, **kwargs)
    raise ValueError(f"unknown detector {kind!r}; choose from {list(DETECTORS)}")
