"""Model-free signal diagnostics around a boundary.

Attribution says *which* channels move the model's score; these four
measurements describe *how* each channel's signal changed, using only the
observed data in the windows before and after the boundary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["haar_detail_energy", "signal_diagnostics", "DIAGNOSTIC_COLUMNS"]

DIAGNOSTIC_COLUMNS = {
    "mean_shift": "Standardised difference of means (right - left)",
    "variance_log_ratio": "log of std ratio (right / left); >0 means more volatile",
    "corr_change": "Mean absolute change in correlation with the other channels",
    "persistence": "Share of right-window samples outside left mean +/- 2 std",
    "wavelet_energy_log_ratio": "log ratio of Haar detail (high-frequency) energy",
}


def haar_detail_energy(x: np.ndarray, levels: int = 4) -> float:
    """Total detail-coefficient energy of a multi-level Haar transform."""
    a = np.asarray(x, dtype=float)
    a = a - a.mean()
    energy = 0.0
    for _ in range(levels):
        n = (len(a) // 2) * 2
        if n < 2:
            break
        a = a[:n]
        det = (a[0::2] - a[1::2]) / np.sqrt(2.0)
        a = (a[0::2] + a[1::2]) / np.sqrt(2.0)
        energy += float(np.sum(det**2))
    return energy


def _safe_corr(M: np.ndarray) -> np.ndarray:
    sd = M.std(axis=0)
    ok = sd > 1e-12
    C = np.zeros((M.shape[1], M.shape[1]))
    if ok.sum() >= 2:
        C[np.ix_(ok, ok)] = np.corrcoef(M[:, ok], rowvar=False)
    return np.nan_to_num(C)


def signal_diagnostics(
    Z: np.ndarray,
    tau: int,
    window: int,
    channel_names=None,
    eps: float = 1e-8,
) -> pd.DataFrame:
    Z = np.asarray(Z, dtype=float)
    T, D = Z.shape
    L = Z[max(0, tau - window): tau]
    R = Z[tau: min(T, tau + window)]
    mL, mR = L.mean(axis=0), R.mean(axis=0)
    sL, sR = L.std(axis=0), R.std(axis=0)

    mean_shift = (mR - mL) / np.sqrt((sL**2 + sR**2) / 2 + eps)
    var_ratio = np.log((sR + eps) / (sL + eps))
    dC = np.abs(_safe_corr(R) - _safe_corr(L))
    corr_change = dC.sum(axis=1) / max(D - 1, 1)
    persistence = np.mean(np.abs(R - mL) > 2 * sL + eps, axis=0)
    eL = np.array([haar_detail_energy(L[:, j]) for j in range(D)])
    eR = np.array([haar_detail_energy(R[:, j]) for j in range(D)])
    wav = np.log((eR + eps) / (eL + eps))

    names = list(channel_names) if channel_names is not None else [f"ch{j}" for j in range(D)]
    return pd.DataFrame(
        {
            "channel": names,
            "mean_shift": mean_shift,
            "variance_log_ratio": var_ratio,
            "corr_change": corr_change,
            "persistence": persistence,
            "wavelet_energy_log_ratio": wav,
        }
    )
