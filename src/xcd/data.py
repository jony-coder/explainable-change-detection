"""Data: a synthetic benchmark with ground truth, plus loaders for real CSVs.

The synthetic generator produces correlated multichannel telemetry-like
signals (shared latent factors + per-channel seasonality + noise) and injects
one known change into a known subset of channels.  Because the affected
channels are known, it lets us test explanations against ground truth - which
real fault-injection datasets usually cannot offer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["CHANGE_TYPES", "Case", "make_synthetic_case", "make_synthetic_stream", "load_csv", "load_skab"]

CHANGE_TYPES = ("mean_shift", "variance", "frequency", "drift")


@dataclass
class Case:
    X: np.ndarray
    channel_names: list[str]
    tau: int | None = None                       # true boundary, if known
    affected: np.ndarray | None = None           # truly affected channels, if known
    change_type: str | None = None
    meta: dict = field(default_factory=dict)


def _ar1(rng, T, phi):
    x = np.zeros(T)
    e = rng.normal(size=T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x * np.sqrt(1 - phi**2)


def make_synthetic_case(
    n_channels: int = 20,
    length: int = 600,
    n_affected: int = 3,
    change_type: str = "mean_shift",
    strength: float = 1.0,
    n_factors: int = 3,
    seed: int = 0,
) -> Case:
    """One multivariate series with a single injected change.

    ``strength`` scales the change size (1.0 = clearly visible but not trivial).
    """
    if change_type not in CHANGE_TYPES:
        raise ValueError(f"change_type must be one of {CHANGE_TYPES}")
    rng = np.random.default_rng(seed)
    T, D = length, n_channels
    t = np.arange(T)

    F = np.stack([_ar1(rng, T, rng.uniform(0.3, 0.8)) for _ in range(n_factors)], axis=1)
    load = rng.normal(scale=0.5, size=(D, n_factors))
    periods = rng.uniform(8, 30, size=D)
    phases = rng.uniform(0, 2 * np.pi, size=D)
    amps = rng.uniform(0.2, 0.8, size=D)
    noise_sd = rng.uniform(0.3, 0.6, size=D)

    tau = int(rng.integers(int(0.35 * T), int(0.65 * T)))
    affected = np.sort(rng.choice(D, size=n_affected, replace=False))
    is_aff = np.isin(np.arange(D), affected)

    common = F @ load.T
    seasonal = amps * np.sin(2 * np.pi * t[:, None] / periods + phases)
    noise = rng.normal(size=(T, D)) * noise_sd
    sd = (common + seasonal + noise).std(axis=0)  # natural spread of each channel
    post = t >= tau
    sign = rng.choice([-1, 1], size=D)
    size = rng.uniform(1.0, 2.0, size=D) * strength

    if change_type == "mean_shift":
        delta = np.where(is_aff, sign * size * sd, 0.0)
        X = common + seasonal + noise + post[:, None] * delta
    elif change_type == "variance":
        scale = np.where(is_aff, 1.0 + 1.5 * size, 1.0)
        X = common + seasonal + noise * np.where(post[:, None], scale, 1.0)
    elif change_type == "frequency":
        new_periods = np.maximum(periods / (1.0 + 2.0 * size), 2.5)
        seasonal2 = amps * (1.0 + size) * np.sin(2 * np.pi * t[:, None] / new_periods + phases)
        X = common + np.where(post[:, None] & is_aff, seasonal2, seasonal) + noise
    else:  # drift: ramp over 40 samples, then hold
        ramp = np.clip((t - tau) / 40.0, 0, 1)
        delta = np.where(is_aff, sign * size * sd, 0.0)
        X = common + seasonal + noise + ramp[:, None] * delta

    # Heterogeneous units, like real telemetry (CPU %, memory MB, latency ms ...)
    X = X * rng.uniform(0.5, 50, size=D) + rng.uniform(-100, 100, size=D)
    names = [f"svc{j // 4}_{['cpu', 'mem', 'lat', 'net'][j % 4]}" for j in range(D)]
    return Case(X=X, channel_names=names, tau=tau, affected=affected, change_type=change_type,
                meta={"seed": seed, "strength": strength})


def load_csv(path, time_col: str | None = None, label_cols=(), sep: str | None = None) -> Case:
    """Load a wide CSV (one column per channel). Non-numeric columns are dropped."""
    df = pd.read_csv(path, sep=sep, engine="python")
    if time_col and time_col in df:
        df = df.drop(columns=[time_col])
    df = df.drop(columns=[c for c in label_cols if c in df])
    num = df.select_dtypes("number").ffill().bfill()
    if num.shape[1] == 0:
        raise ValueError("no numeric columns found")
    return Case(X=num.to_numpy(float), channel_names=list(num.columns), meta={"source": str(path)})


def load_skab(path) -> Case:
    """Load one file of the public SKAB benchmark (Skoltech Anomaly Benchmark).

    SKAB files are ';'-separated with a ``datetime`` column, eight sensor
    channels and ``anomaly`` / ``changepoint`` label columns.  The first
    labelled change point (if any) becomes the ground-truth boundary.
    Dataset: https://github.com/waico/SKAB
    """
    df = pd.read_csv(path, sep=";")
    tau = None
    if "changepoint" in df and df["changepoint"].astype(float).sum() > 0:
        tau = int(np.flatnonzero(df["changepoint"].to_numpy(float) > 0)[0])
    elif "anomaly" in df and df["anomaly"].astype(float).sum() > 0:
        tau = int(np.flatnonzero(df["anomaly"].to_numpy(float) > 0)[0])
    sensors = df.drop(columns=[c for c in ("datetime", "anomaly", "changepoint") if c in df])
    sensors = sensors.select_dtypes("number").ffill().bfill()
    return Case(X=sensors.to_numpy(float), channel_names=list(sensors.columns), tau=tau,
                meta={"source": str(Path(path).name), "dataset": "SKAB"})


def make_synthetic_stream(
    length: int = 3000,
    n_changes: int = 4,
    n_channels: int = 20,
    n_affected: int = 3,
    change_types=None,
    strength: float = 1.0,
    warmup: int = 600,
    min_gap: int = 400,
    seed: int = 0,
) -> Case:
    """A long recording with several changes at known times, for streaming.

    Changes are cumulative (a shifted level stays shifted), each hits its own
    random set of channels, and none happens during the first ``warmup``
    samples, which a streaming detector uses for calibration.  Ground truth is
    in ``meta["taus"]``, ``meta["affected"]`` and ``meta["types"]``.
    """
    rng = np.random.default_rng(seed)
    T, D = length, n_channels
    t = np.arange(T)
    types = list(change_types) if change_types else list(CHANGE_TYPES)

    # change times: after warm-up, at least `min_gap` apart
    slots = np.arange(warmup + min_gap // 2, T - min_gap // 2, min_gap)
    if len(slots) < n_changes:
        raise ValueError("stream too short for that many changes; raise length or lower min_gap")
    taus = np.sort(rng.choice(slots, size=n_changes, replace=False))
    taus = taus + rng.integers(-min_gap // 6, min_gap // 6 + 1, size=n_changes)

    F = np.stack([_ar1(rng, T, rng.uniform(0.3, 0.8)) for _ in range(3)], axis=1)
    load = rng.normal(scale=0.5, size=(D, 3))
    common = F @ load.T
    amps = rng.uniform(0.2, 0.8, size=D)
    freq = np.tile(1.0 / rng.uniform(8, 30, size=D), (T, 1))      # cycles per sample
    noise_sd = np.tile(rng.uniform(0.3, 0.6, size=D), (T, 1))
    amp = np.tile(amps, (T, 1))
    level = np.zeros((T, D))
    sd = np.sqrt((load**2).sum(1) * 0.9 + amps**2 / 2 + noise_sd[0] ** 2)  # rough natural spread

    affected, kinds = [], []
    for tau in taus:
        kind = types[int(rng.integers(len(types)))]
        aff = np.sort(rng.choice(D, size=n_affected, replace=False))
        size = rng.uniform(1.0, 2.0, size=n_affected) * strength
        post = t >= tau
        if kind == "mean_shift":
            level[np.ix_(post, aff)] += rng.choice([-1, 1], size=n_affected) * size * sd[aff]
        elif kind == "drift":
            ramp = np.clip((t - tau) / 40.0, 0, 1)[:, None]
            level[:, aff] += ramp * rng.choice([-1, 1], size=n_affected) * size * sd[aff]
        elif kind == "variance":
            noise_sd[np.ix_(post, aff)] *= 1.0 + 1.5 * size
        else:  # frequency
            freq[np.ix_(post, aff)] *= 1.0 + 2.0 * size
            freq[:, aff] = np.minimum(freq[:, aff], 0.4)
            amp[np.ix_(post, aff)] *= 1.0 + size
        affected.append(aff)
        kinds.append(kind)

    phase = 2 * np.pi * np.cumsum(freq, axis=0) + rng.uniform(0, 2 * np.pi, size=D)
    X = common + amp * np.sin(phase) + rng.normal(size=(T, D)) * noise_sd + level
    X = X * rng.uniform(0.5, 50, size=D) + rng.uniform(-100, 100, size=D)
    names = [f"svc{j // 4}_{['cpu', 'mem', 'lat', 'net'][j % 4]}" for j in range(D)]
    return Case(X=X, channel_names=names, tau=int(taus[0]), affected=affected[0], change_type=kinds[0],
                meta={"seed": seed, "taus": [int(x) for x in taus], "affected": affected,
                      "types": kinds, "warmup": warmup, "strength": strength})
