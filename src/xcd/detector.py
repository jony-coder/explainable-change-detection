"""Change-point detectors with a differentiable boundary score.

Every detector exposes the same contract, which is what makes the boundary
explainable:

* ``raw_profile(Z)``  - cosine distance between the embeddings of the window
  just before and just after every candidate boundary ``t``.
* ``smoothed_profile(Z)`` - moving average of the raw profile.
* ``select_boundary(Z)`` - arg-max of the smoothed profile (a discrete step
  that is held fixed during attribution).
* ``score(Z, tau)`` - the smoothed profile value at a *fixed* boundary ``tau``,
  as a scalar function of the whole input ``Z``.
* ``grad(Z, tau)`` - the exact gradient of ``score`` w.r.t. ``Z``.

Convention: boundary ``t`` separates sample ``t - 1`` from sample ``t``.  The
left window is ``Z[t - w : t]`` and the right window is ``Z[t : t + w]``, so
valid boundaries are ``w <= t <= T - w``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = ["BaseDetector", "WindowStatDetector"]


class BaseDetector(ABC):
    """Shared standardisation, smoothing and boundary-selection logic."""

    def __init__(self, window: int = 50, smoothing: int = 5):
        if window < 4:
            raise ValueError("window must be >= 4")
        if smoothing < 1 or smoothing % 2 == 0:
            raise ValueError("smoothing must be a positive odd integer")
        self.window = int(window)
        self.smoothing = int(smoothing)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    # ------------------------------------------------------------------ setup
    def fit(self, X: np.ndarray) -> "BaseDetector":
        """Store per-channel standardisation constants (per-case z-score)."""
        X = _as_2d(X)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.std_ = np.where(sd < 1e-12, 1.0, sd)
        self.n_channels_ = X.shape[1]
        self._fit_model(self.standardize(X))
        return self

    def _fit_model(self, Z: np.ndarray) -> None:  # pragma: no cover - hook
        """Optional hook for detectors that learn an encoder."""

    def adapt(self, X: np.ndarray) -> None:
        """Adapt to a new regime after a confirmed change (streaming).

        Default: no-op.  Keeps the standardisation of the original fit.
        """

    def standardize(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("call fit() first")
        return (_as_2d(X) - self.mean_) / self.std_

    # --------------------------------------------------------------- profile
    def valid_range(self, T: int) -> tuple[int, int]:
        """Inclusive range of valid boundaries for a series of length T."""
        lo, hi = self.window, T - self.window
        if hi < lo:
            raise ValueError(f"series of length {T} is too short for window {self.window}")
        return lo, hi

    def offsets(self, tau: int, T: int) -> np.ndarray:
        """Smoothing offsets around ``tau`` that land on valid boundaries."""
        lo, hi = self.valid_range(T)
        if not lo <= tau <= hi:
            raise ValueError(f"boundary {tau} outside valid range [{lo}, {hi}]")
        h = self.smoothing // 2
        o = np.arange(-h, h + 1)
        t = tau + o
        return o[(t >= lo) & (t <= hi)]

    @abstractmethod
    def raw_profile(self, Z: np.ndarray) -> np.ndarray:
        """Length-T array; NaN where the boundary is not valid."""

    def smoothed_profile(self, Z: np.ndarray) -> np.ndarray:
        raw = self.raw_profile(Z)
        T = len(raw)
        lo, hi = self.valid_range(T)
        out = np.full(T, np.nan)
        for tau in range(lo, hi + 1):
            out[tau] = raw[tau + self.offsets(tau, T)].mean()
        return out

    def select_boundary(self, Z: np.ndarray) -> int:
        return int(np.nanargmax(self.smoothed_profile(Z)))

    def select_boundaries(self, Z: np.ndarray, n: int = 3, min_gap: int | None = None) -> list[int]:
        """Top-``n`` boundaries with non-maximum suppression."""
        prof = self.smoothed_profile(Z).copy()
        gap = self.window if min_gap is None else min_gap
        picks: list[int] = []
        while len(picks) < n and np.isfinite(prof).any():
            t = int(np.nanargmax(prof))
            picks.append(t)
            prof[max(0, t - gap): t + gap + 1] = np.nan
        return sorted(picks)

    # ------------------------------------------------------ explained scalar
    @abstractmethod
    def score(self, Z: np.ndarray, tau: int) -> float:
        """Smoothed change score at the fixed boundary ``tau``."""

    @abstractmethod
    def grad(self, Z: np.ndarray, tau: int) -> np.ndarray:
        """Gradient of ``score(Z, tau)`` with respect to ``Z`` (shape T x D)."""

    def receptive_span(self, tau: int, T: int) -> tuple[int, int]:
        """Half-open time range of samples that can influence ``score``."""
        o = self.offsets(tau, T)
        return int(tau + o.min() - self.window), int(tau + o.max() + self.window)


class WindowStatDetector(BaseDetector):
    """Calibrated window-statistics detector with an exact analytic gradient.

    Each window is embedded per channel by its mean, log standard deviation and
    log roughness (RMS of first differences, sensitive to frequency changes),
    and each embedding coordinate is divided by its *natural variability*
    (a robust spread of the difference between windows ``w`` apart, estimated
    in ``fit``):

        phi(W) = [mean(W), 0.5 * log(var(W) + eps), 0.5 * log(mean(diff(W)^2) + eps)]
        e(W)   = phi(W) @ P,   P = diag(1/sigma) @ C^(-1/2)

    where ``C`` is a shrunk, robust covariance of the scaled differences
    (whitening; set ``whiten=False`` for per-feature scaling only).  The change
    score is the mean squared distance between the left and right embeddings,
    ``||e(L) - e(R)||^2 / (2D)`` - a Mahalanobis distance that is about 1 when
    nothing changes.  Channels that move together as usual (shared load) are
    discounted; a channel scores highly when it moves more than its normal
    window-to-window noise or breaks its usual co-movement.  Every step is closed-form, so the
    gradient is exact - which makes Integrated Gradients and completeness
    checks reliable.  See :class:`xcd.torch_detector.ContrastiveDetector` for a
    learned (contrastive) encoder with the same interface.
    """

    def __init__(
        self,
        window: int = 50,
        smoothing: int = 11,
        eps: float = 1e-2,
        whiten: bool = False,
        shrinkage: float = 0.2,
        aggregation: str = "lse",
        beta: float = 0.5,
        sigma_pooling: float = 0.0,
        seed: int = 0,
    ):
        super().__init__(window=window, smoothing=smoothing)
        if aggregation not in ("mean", "lse"):
            raise ValueError("aggregation must be 'mean' or 'lse'")
        self.aggregation = aggregation
        self.beta = float(beta)
        if not 0.0 <= sigma_pooling <= 1.0:
            raise ValueError("sigma_pooling must be in [0, 1]")
        self.sigma_pooling = float(sigma_pooling)
        self.eps = float(eps)
        self.whiten = bool(whiten)
        self.shrinkage = float(shrinkage)
        self.seed = int(seed)  # deterministic; kept for a uniform API

    def _phi(self, W):
        m = W.mean(axis=1)
        v = W.var(axis=1)
        r = (np.diff(W, axis=1) ** 2).mean(axis=1)  # roughness: high-frequency content
        phi = np.concatenate([m, 0.5 * np.log(v + self.eps), 0.5 * np.log(r + self.eps)], axis=1)
        return phi, m, (v, r)

    def _noise_scale(self, Z: np.ndarray):
        """Robust per-feature spread of window-to-window differences."""
        w = self.window
        W = sliding_window_view(Z, w, axis=0).transpose(0, 2, 1)
        phi, _, _ = self._phi(W)
        diff = phi[w:] - phi[:-w]
        med = np.median(diff, axis=0)
        sigma = np.maximum(1.4826 * np.median(np.abs(diff - med), axis=0), 1e-3)
        if self.sigma_pooling > 0:
            # Shrink each feature's noise scale (in log space) toward the median of its
            # feature type (mean / log-std / roughness).  Short calibration periods give
            # noisy per-feature estimates; pooling trades a little bias for stability.
            D = Z.shape[1]
            logs = np.log(sigma).reshape(3, D)
            pooled = np.median(logs, axis=1, keepdims=True)
            sigma = np.exp((1 - self.sigma_pooling) * logs + self.sigma_pooling * pooled).ravel()
        return sigma, diff, med

    def _fit_model(self, Z: np.ndarray) -> None:
        sigma, diff, med = self._noise_scale(Z)
        self.sigma_ = sigma
        if not self.whiten:
            self.P_ = np.diag(1.0 / sigma)
            return
        # Robust, shrunk covariance of window-to-window differences.  Clipping
        # limits the influence of the (few) differences that span a real change.
        u = np.clip((diff - med) / sigma, -4, 4)
        C = np.cov(u, rowvar=False)
        C = (1 - self.shrinkage) * C + self.shrinkage * np.diag(np.diag(C))
        vals, vecs = np.linalg.eigh(C)
        vals = np.maximum(vals, 1e-3 * vals.max())
        inv_sqrt = (vecs / np.sqrt(vals)) @ vecs.T
        self.P_ = np.diag(1.0 / sigma) @ inv_sqrt  # e = phi @ P

    def adapt(self, X: np.ndarray) -> None:
        """After a change, widen each feature's noise scale if the new regime
        is noisier (never narrow it), in the units of the original fit.

        A variance or frequency change makes a channel permanently noisier;
        without this, its features would keep exceeding the old noise scale
        and raise alarm after alarm.  Only for ``whiten=False``.
        """
        if self.whiten:
            return
        new, _, _ = self._noise_scale(self.standardize(X))
        self.sigma_ = np.maximum(self.sigma_, new)
        self.P_ = np.diag(1.0 / self.sigma_)

    # ------------------------------------------------------------ internals
    def _embed(self, W: np.ndarray):
        phi, m, v = self._phi(W)
        return phi @ self.P_, m, v

    def _embed_backward(self, W, m, vr, g_e):
        v, r = vr
        D = W.shape[2]
        w = W.shape[1]
        g_phi = g_e @ self.P_.T
        g_m, g_ls, g_lr = g_phi[:, :D], g_phi[:, D:2 * D], g_phi[:, 2 * D:]
        g_v = g_ls * 0.5 / (v + self.eps)
        g_r = g_lr * 0.5 / (r + self.eps)
        g = g_m[:, None, :] / w + g_v[:, None, :] * 2.0 * (W - m[:, None, :]) / w
        g_u = g_r[:, None, :] * 2.0 * np.diff(W, axis=1) / (w - 1)  # d r / d(x[t+1]-x[t])
        g[:, 1:, :] += g_u
        g[:, :-1, :] -= g_u
        return g

    def _dist(self, a, b, return_weights: bool = False):
        """Aggregate per-feature squared differences ``c`` into one distance.

        * ``mean``: average of ``c`` (dense changes).
        * ``lse``: smooth maximum ``log(mean(exp(beta * c))) / beta`` - keeps
          sparse changes (few channels) from being diluted by many quiet ones.
        Optionally returns ``d(dist)/dc`` for backprop.
        """
        c = (a - b) ** 2
        k = c.shape[1]
        if self.aggregation == "mean":
            d = c.sum(axis=1) / k
            wts = np.full_like(c, 1.0 / k)
        else:
            z = self.beta * c
            zmax = z.max(axis=1, keepdims=True)
            ez = np.exp(z - zmax)
            d = (np.log(ez.mean(axis=1)) + zmax[:, 0]) / self.beta
            wts = ez / ez.sum(axis=1, keepdims=True)
        return (d, wts) if return_weights else d

    def _pairs(self, Z, tau):
        w = self.window
        ts = tau + self.offsets(tau, len(Z))
        L = np.stack([Z[t - w: t] for t in ts])
        R = np.stack([Z[t: t + w] for t in ts])
        return ts, L, R

    # -------------------------------------------------------------- public
    def raw_profile(self, Z: np.ndarray) -> np.ndarray:
        Z = _as_2d(Z)
        T = len(Z)
        lo, hi = self.valid_range(T)
        W = sliding_window_view(Z, self.window, axis=0).transpose(0, 2, 1)  # (T-w+1, w, D)
        e, _, _ = self._embed(W)
        d = self._dist(e[lo - self.window: hi - self.window + 1], e[lo: hi + 1])
        out = np.full(T, np.nan)
        out[lo: hi + 1] = d
        return out

    def score(self, Z: np.ndarray, tau: int) -> float:
        Z = _as_2d(Z)
        _, L, R = self._pairs(Z, tau)
        eL, *_ = self._embed(L)
        eR, *_ = self._embed(R)
        return float(self._dist(eL, eR).mean())

    def grad(self, Z: np.ndarray, tau: int) -> np.ndarray:
        Z = _as_2d(Z)
        w = self.window
        ts, L, R = self._pairs(Z, tau)
        eL, mL, vL = self._embed(L)
        eR, mR, vR = self._embed(R)
        n = eL.shape[0]
        _, wts = self._dist(eL, eR, return_weights=True)
        g_eL = 2.0 * (eL - eR) * wts / n
        gL = self._embed_backward(L, mL, vL, g_eL)
        gR = self._embed_backward(R, mR, vR, -g_eL)
        G = np.zeros_like(Z, dtype=float)
        for i, t in enumerate(ts):
            G[t - w: t] += gL[i]
            G[t: t + w] += gR[i]
        return G


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("expected an array of shape (time, channels)")
    return X
