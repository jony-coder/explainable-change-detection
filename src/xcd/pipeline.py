"""One call from raw multichannel data to a checked explanation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .attribution import Attribution, attribute, make_baseline
from .detector import BaseDetector
from .diagnostics import signal_diagnostics
from .faithfulness import FaithfulnessResult, evaluate_ranking
from .registry import make_detector

__all__ = ["ChangeExplanation", "explain_change"]


@dataclass
class ChangeExplanation:
    tau: int
    channel_names: list[str]
    Z: np.ndarray
    profile: np.ndarray
    smoothed_profile: np.ndarray
    attribution: Attribution
    faithfulness: FaithfulnessResult
    diagnostics: pd.DataFrame
    window: int
    detector: BaseDetector | None = None

    def top_channels(self, k: int = 5) -> pd.DataFrame:
        """Ranked channels joined with their signal diagnostics."""
        idx = self.attribution.ranking[:k]
        df = self.diagnostics.iloc[idx].copy()
        df.insert(1, "attribution", self.attribution.channel_scores[idx])
        df.insert(0, "rank", np.arange(1, len(idx) + 1))
        return df.reset_index(drop=True)

    def summary(self) -> dict:
        f = self.faithfulness.as_dict()
        return {
            "boundary": self.tau,
            "score": self.attribution.score,
            "detector": type(self.detector).__name__ if self.detector is not None else None,
            "method": self.attribution.method,
            "baseline": self.attribution.baseline_name,
            "completeness_gap": self.attribution.completeness_gap,
            "top_channels": [self.channel_names[i] for i in self.attribution.ranking[: f["k"]]],
            **{k: v for k, v in f.items() if k != "k"},
            "budget_k": f["k"],
        }


def explain_change(
    X: np.ndarray,
    window: int = 50,
    method: str = "ig",
    baseline: str = "no_change",
    budget: int = 5,
    n_random: int = 30,
    channel_names=None,
    detector: BaseDetector | None = None,
    tau: int | None = None,
    seed: int = 0,
    ig_steps: int = 64,
    aggregate: str = "signed",
    detector_kind: str = "window_stat",
    detector_kwargs: dict | None = None,
) -> ChangeExplanation:
    """Detect the strongest change boundary and explain it.

    Pass ``tau`` to explain a boundary chosen elsewhere instead of the
    detector's own arg-max.  Choose the detector with ``detector_kind``
    (``"window_stat"`` or ``"contrastive"``) or pass a ready ``detector``.
    """
    X = np.asarray(X, dtype=float)
    det = detector or make_detector(detector_kind, window=window, seed=seed, **(detector_kwargs or {}))
    if det.mean_ is None:
        det.fit(X)
    Z = det.standardize(X)
    raw = det.raw_profile(Z)
    smooth = det.smoothed_profile(Z)
    tau = det.select_boundary(Z) if tau is None else int(tau)

    attr = attribute(det, Z, tau, method=method, baseline=baseline, steps=ig_steps, how=aggregate)
    B = make_baseline(Z, tau, det.window, baseline)
    faith = evaluate_ranking(det, Z, B, tau, attr.ranking, k=budget, n_random=n_random, seed=seed)
    names = list(channel_names) if channel_names is not None else [f"ch{j}" for j in range(X.shape[1])]
    diag = signal_diagnostics(Z, tau, det.window, channel_names=names)
    return ChangeExplanation(tau=tau, channel_names=names, Z=Z, profile=raw, smoothed_profile=smooth,
                             attribution=attr, faithfulness=faith, diagnostics=diag, window=det.window,
                             detector=det)
