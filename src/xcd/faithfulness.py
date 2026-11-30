"""Faithfulness tests: does the ranking capture what drives the score?

* **Deletion** - replace the top-k channels by the baseline and measure how
  much of the score disappears.
* **Insertion** - start from the baseline, restore the top-k observed channels
  and measure how much of the score comes back.

Both are normalised by ``s(Z) - s(B)`` and compared against random channel
orderings at the same budget, with the detector and boundary held fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import BaseDetector

__all__ = ["FaithfulnessResult", "deletion_insertion", "evaluate_ranking", "precision_at_k"]


def _swap(src: np.ndarray, dst: np.ndarray, channels) -> np.ndarray:
    out = dst.copy()
    if len(channels):
        out[:, channels] = src[:, channels]
    return out


def deletion_insertion(det: BaseDetector, Z, B, tau, ranking, k: int) -> tuple[float, float]:
    """Normalised (deletion effect, insertion recovery) for the first k channels."""
    sZ, sB = det.score(Z, tau), det.score(B, tau)
    denom = sZ - sB
    if abs(denom) < 1e-12:
        return float("nan"), float("nan")
    top = np.asarray(ranking[:k], dtype=int)
    s_del = det.score(_swap(B, Z, top), tau)   # top-k removed
    s_ins = det.score(_swap(Z, B, top), tau)   # top-k restored into baseline
    return float((sZ - s_del) / denom), float((s_ins - sB) / denom)


@dataclass
class FaithfulnessResult:
    k: int
    deletion: float
    insertion: float
    random_deletion_mean: float
    random_insertion_mean: float
    deletion_p: float   # share of random orderings at least as good (empirical p-value)
    insertion_p: float
    deletion_curve: np.ndarray = field(repr=False)
    insertion_curve: np.ndarray = field(repr=False)

    @property
    def deletion_advantage(self) -> float:
        return self.deletion - self.random_deletion_mean

    @property
    def insertion_advantage(self) -> float:
        return self.insertion - self.random_insertion_mean

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "deletion": self.deletion,
            "insertion": self.insertion,
            "random_deletion_mean": self.random_deletion_mean,
            "random_insertion_mean": self.random_insertion_mean,
            "deletion_advantage": self.deletion_advantage,
            "insertion_advantage": self.insertion_advantage,
            "deletion_p": self.deletion_p,
            "insertion_p": self.insertion_p,
            "deletion_auc": float(np.nanmean(self.deletion_curve)),
            "insertion_auc": float(np.nanmean(self.insertion_curve)),
        }


def evaluate_ranking(
    det: BaseDetector,
    Z: np.ndarray,
    B: np.ndarray,
    tau: int,
    ranking: np.ndarray,
    k: int = 5,
    n_random: int = 30,
    seed: int = 0,
    curves: bool = True,
) -> FaithfulnessResult:
    D = Z.shape[1]
    k = int(min(k, D))
    dele, ins = deletion_insertion(det, Z, B, tau, ranking, k)
    rng = np.random.default_rng(seed)
    rd, ri = [], []
    for _ in range(n_random):
        perm = rng.permutation(D)
        a, b = deletion_insertion(det, Z, B, tau, perm, k)
        rd.append(a)
        ri.append(b)
    rd, ri = np.array(rd), np.array(ri)
    if curves:
        dc, ic = zip(*(deletion_insertion(det, Z, B, tau, ranking, j) for j in range(1, D + 1)))
        dc, ic = np.array(dc), np.array(ic)
    else:
        dc = ic = np.array([np.nan])
    return FaithfulnessResult(
        k=k,
        deletion=dele,
        insertion=ins,
        random_deletion_mean=float(np.nanmean(rd)),
        random_insertion_mean=float(np.nanmean(ri)),
        deletion_p=float((np.sum(rd >= dele) + 1) / (n_random + 1)),
        insertion_p=float((np.sum(ri >= ins) + 1) / (n_random + 1)),
        deletion_curve=dc,
        insertion_curve=ic,
    )


def precision_at_k(ranking, true_channels, k: int | None = None) -> float:
    """Share of the top-k ranked channels that are truly affected.

    Only available when ground truth is known (e.g. synthetic data).  This
    measures *agreement with the data-generating process*, which is a
    different question from faithfulness to the model.
    """
    true = set(int(c) for c in true_channels)
    k = len(true) if k is None else k
    if k == 0:
        return float("nan")
    return len(true.intersection(int(c) for c in ranking[:k])) / k
