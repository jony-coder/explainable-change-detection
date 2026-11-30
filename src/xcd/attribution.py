"""Feature attribution for a detector's score at a fixed boundary.

All methods explain the same scalar, ``detector.score(Z, tau)``, while the
discrete boundary-selection step stays fixed.  Attributions are returned per
(time, channel) where available and aggregated into a per-channel ranking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detector import BaseDetector

__all__ = [
    "BASELINES",
    "METHODS",
    "Attribution",
    "make_baseline",
    "integrated_gradients",
    "gradient_x_input",
    "occlusion",
    "attribute",
]

BASELINES = ("no_change", "zeros")
METHODS = ("ig", "gxi", "occlusion")


@dataclass
class Attribution:
    method: str
    baseline_name: str
    values: np.ndarray          # (T, D) time-resolved attributions (occlusion: spread over span)
    channel_scores: np.ndarray  # (D,) aggregated scores used for ranking
    ranking: np.ndarray         # channel indices, most important first
    score: float                # s(Z)
    baseline_score: float       # s(B)

    @property
    def completeness_gap(self) -> float:
        """|sum(attr) - (s(Z) - s(B))| relative to |s(Z) - s(B)|."""
        delta = self.score - self.baseline_score
        if abs(delta) < 1e-12:
            return float("nan")
        return float(abs(self.values.sum() - delta) / abs(delta))


def make_baseline(Z: np.ndarray, tau: int, window: int, kind: str = "no_change") -> np.ndarray:
    """Reference input B.

    * ``no_change``: every channel held at its mean over the ``window`` samples
      before ``tau`` - "what the system looked like if nothing had changed".
    * ``zeros``: the per-case mean (zero after standardisation).
    """
    if kind == "no_change":
        ref = Z[max(0, tau - window): tau].mean(axis=0)
        return np.broadcast_to(ref, Z.shape).copy()
    if kind == "zeros":
        return np.zeros_like(Z)
    raise ValueError(f"unknown baseline {kind!r}; choose from {BASELINES}")


def integrated_gradients(det: BaseDetector, Z, tau, B, steps: int = 64) -> np.ndarray:
    """IG with the midpoint Riemann rule (avoids evaluating exactly at B)."""
    alphas = (np.arange(steps) + 0.5) / steps
    diff = Z - B
    total = np.zeros_like(Z, dtype=float)
    for a in alphas:
        total += det.grad(B + a * diff, tau)
    return diff * total / steps


def gradient_x_input(det: BaseDetector, Z, tau, B) -> np.ndarray:
    return (Z - B) * det.grad(Z, tau)


def occlusion(det: BaseDetector, Z, tau, B) -> np.ndarray:
    """Per-channel drop in score when that channel is replaced by the baseline.

    Returned as a (T, D) array with each channel's effect spread uniformly over
    the receptive span, so it plugs into the same aggregation as the others.
    """
    T, D = Z.shape
    s = det.score(Z, tau)
    eff = np.empty(D)
    for j in range(D):
        Zj = Z.copy()
        Zj[:, j] = B[:, j]
        eff[j] = s - det.score(Zj, tau)
    a, b = det.receptive_span(tau, T)
    out = np.zeros_like(Z, dtype=float)
    out[a:b] = eff / (b - a)
    return out


def aggregate(values: np.ndarray, how: str = "signed") -> np.ndarray:
    if how == "abs":
        return np.abs(values).sum(axis=0)
    if how == "signed":
        return values.sum(axis=0)
    raise ValueError("aggregate must be 'abs' or 'signed'")


def attribute(
    det: BaseDetector,
    Z: np.ndarray,
    tau: int,
    method: str = "ig",
    baseline: str = "no_change",
    steps: int = 64,
    how: str = "signed",
) -> Attribution:
    """Explain ``det.score(Z, tau)``.

    ``how="signed"`` (default) ranks channels by their net contribution, which
    is what IG's completeness property guarantees sums to ``s(Z) - s(B)``.
    ``how="abs"`` sums absolute per-timestep values instead; benchmarks show
    it is far less reliable because opposite-signed terms inside one channel
    inflate its score.
    """
    B = make_baseline(Z, tau, det.window, baseline)
    if method == "ig":
        vals = integrated_gradients(det, Z, tau, B, steps=steps)
    elif method == "gxi":
        vals = gradient_x_input(det, Z, tau, B)
    elif method == "occlusion":
        vals = occlusion(det, Z, tau, B)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    cs = aggregate(vals, how)
    ranking = np.argsort(-cs, kind="stable")
    return Attribution(
        method=method,
        baseline_name=baseline,
        values=vals,
        channel_scores=cs,
        ranking=ranking,
        score=det.score(Z, tau),
        baseline_score=det.score(B, tau),
    )
