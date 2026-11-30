"""Matplotlib figures used by the CLI report and the Streamlit dashboard."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from .pipeline import ChangeExplanation  # noqa: E402

INK = "#1f2937"
ACCENT = "#2563eb"
MUTED = "#9ca3af"
WARN = "#dc2626"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.title.set_color(INK)


def plot_profile(exp: ChangeExplanation, true_tau: int | None = None, ax=None):
    ax = ax or plt.subplots(figsize=(9, 2.4))[1]
    ax.plot(exp.profile, color=MUTED, lw=0.8, label="raw change profile")
    ax.plot(exp.smoothed_profile, color=ACCENT, lw=1.6, label="smoothed")
    ax.axvline(exp.tau, color=INK, ls="--", lw=1, label=f"detected boundary ({exp.tau})")
    if true_tau is not None:
        ax.axvline(true_tau, color=WARN, ls=":", lw=1.2, label=f"true boundary ({true_tau})")
    ax.set_title("Where did the system change?", fontsize=10, loc="left")
    ax.set_xlabel("time", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    _style(ax)
    return ax.figure


def plot_top_signals(exp: ChangeExplanation, k: int = 4, true_channels=None, offset: int = 0):
    """``offset`` shifts the time axis (e.g. to global sample indices in streaming)."""
    idx = exp.attribution.ranking[:k]
    a = max(0, exp.tau - 2 * exp.window)
    b = min(len(exp.Z), exp.tau + 2 * exp.window)
    fig, axes = plt.subplots(len(idx), 1, figsize=(9, 1.4 * len(idx)), sharex=True)
    axes = np.atleast_1d(axes)
    truth = set(true_channels) if true_channels is not None else set()
    for r, (ax, j) in enumerate(zip(axes, idx), start=1):
        tau = exp.tau + offset
        ax.plot(np.arange(a, b) + offset, exp.Z[a:b, j], color=ACCENT if j in truth or not truth else INK, lw=1)
        ax.axvline(tau, color=INK, ls="--", lw=0.8)
        ax.axvspan(tau - exp.window, tau, color=MUTED, alpha=0.12)
        ax.axvspan(tau, tau + exp.window, color=ACCENT, alpha=0.08)
        tag = "  (truly affected)" if j in truth else ""
        ax.set_title(f"#{r} {exp.channel_names[j]}{tag}", fontsize=8, loc="left")
        _style(ax)
    axes[-1].set_xlabel("time (standardised signal; shaded = left / right windows)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_attribution_bars(exp: ChangeExplanation, k: int = 10):
    idx = exp.attribution.ranking[:k][::-1]
    fig, ax = plt.subplots(figsize=(5, 0.3 * len(idx) + 0.8))
    vals = exp.attribution.channel_scores[idx]
    ax.barh([exp.channel_names[j] for j in idx], vals, color=[ACCENT if v >= 0 else WARN for v in vals])
    ax.set_title(f"Channel contribution ({exp.attribution.method.upper()})", fontsize=10, loc="left")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_faithfulness(exp: ChangeExplanation):
    f = exp.faithfulness
    k = np.arange(1, len(f.deletion_curve) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
    for ax, curve, rnd, title in (
        (axes[0], f.deletion_curve, f.random_deletion_mean, "Deletion: score removed"),
        (axes[1], f.insertion_curve, f.random_insertion_mean, "Insertion: score recovered"),
    ):
        ax.plot(k, curve, color=ACCENT, marker="o", ms=3, lw=1.4, label="ranked by attribution")
        ax.scatter([f.k], [rnd], color=MUTED, zorder=3, label=f"random mean at k={f.k}")
        ax.axvline(f.k, color=MUTED, ls=":", lw=0.8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("number of channels k", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    return fig


def plot_live(Z_recent, start, score_k, score_v, threshold, events=(), true_taus=(), warmup=None,
              channel_names=None, max_channels=20):
    """Live view: recent standardised channels (heat map) + change score vs threshold.

    Z_recent: (n, D) standardised samples with global indices start..start+n-1.
    """
    n, D = Z_recent.shape
    end = start + n
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    show = Z_recent[:, :max_channels].T
    ax1.imshow(np.clip(show, -3, 3), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3,
               extent=[start, end, show.shape[0] - 0.5, -0.5], interpolation="nearest")
    if channel_names is not None and D <= max_channels:
        ax1.set_yticks(range(D))
        ax1.set_yticklabels(channel_names, fontsize=6)
    else:
        ax1.set_ylabel("channel", fontsize=8)
    ax1.set_title("Incoming signals (standardised; red = high, blue = low)", fontsize=10, loc="left")

    if len(score_k):
        m = (score_k >= start) & (score_k < end)
        ax2.plot(score_k[m], score_v[m], color=ACCENT, lw=1.2, label="change score")
    if threshold is not None:
        ax2.axhline(threshold, color=WARN, ls="--", lw=1, label="alarm threshold")
    for ax in (ax1, ax2):
        if warmup is not None and start < warmup:
            ax.axvspan(start, min(warmup, end), color=MUTED, alpha=0.15)
        for tt in true_taus:
            if start <= tt < end:
                ax.axvline(tt, color=INK, ls=":", lw=1)
        for ev in events:
            if start <= ev.tau < end:
                ax.axvline(ev.tau, color=WARN, lw=1.6)
    ax2.set_xlim(start, max(end, start + 1))
    ax2.set_xlabel("sample   (red line = alarm, dotted = true change, grey = warm-up)", fontsize=8)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(fontsize=7, frameon=False, loc="upper left")
    for ax in (ax1, ax2):
        _style(ax)
    fig.tight_layout()
    return fig
