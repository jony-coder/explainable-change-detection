"""Online (streaming) detection and explanation.

Samples arrive one at a time.  ``StreamingExplainer``:

1. **Warm-up** - collects the first ``warmup`` samples (assumed change-free),
   fits the detector on them and calibrates an alarm threshold from the
   no-change score distribution.
2. **Scoring** - for every new sample it scores the newest boundary that now
   has a full window on both sides (``b = t - window - smoothing // 2``).
   That fixed look-ahead is the minimum possible detection delay.
3. **Alarm + confirmation** - when the score crosses the threshold it waits
   ``confirm`` more boundaries, takes the peak as the change time and raises
   an event; a refractory period suppresses duplicate alarms for one change.
4. **Explanation** - each event is explained on the recent buffer with the
   same attribution, faithfulness test and signal diagnostics as the offline
   pipeline.

Memory is bounded: only the last few windows of data are kept.

Any data source can feed it - a CSV replay, a message queue, a sensor - by
calling :meth:`StreamingExplainer.update` with one row at a time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .pipeline import ChangeExplanation, explain_change
from .registry import make_detector

__all__ = ["StreamEvent", "StreamingExplainer", "match_events"]


@dataclass
class StreamEvent:
    tau: int                    # estimated change time (global sample index)
    detected_at: int            # sample index at which the alarm was raised
    score: float                # peak change score
    threshold: float
    explanation: ChangeExplanation | None = field(default=None, repr=False)
    offset: int = 0             # global index of the explanation's first sample

    @property
    def latency(self) -> int:
        """Samples between the estimated change and the alarm."""
        return self.detected_at - self.tau

    def top_channels(self, k: int | None = None) -> list[str]:
        if self.explanation is None:
            return []
        e = self.explanation
        k = k or e.faithfulness.k
        return [e.channel_names[i] for i in e.attribution.ranking[:k]]

    def as_dict(self) -> dict:
        d = {"tau": self.tau, "detected_at": self.detected_at, "latency": self.latency,
             "score": self.score, "threshold": self.threshold}
        if self.explanation is not None:
            f = self.explanation.faithfulness
            d.update(top_channels=self.top_channels(), deletion_advantage=f.deletion_advantage,
                     insertion_advantage=f.insertion_advantage, deletion_p=f.deletion_p)
        return d


class StreamingExplainer:
    def __init__(
        self,
        window: int = 50,
        warmup: int = 600,
        sensitivity: float = 6.0,
        threshold: float | None = None,
        confirm: int | None = None,
        recalibrate: int | None = None,
        detector_kind: str = "window_stat",
        detector_kwargs: dict | None = None,
        explain: bool = True,
        method: str = "ig",
        baseline: str = "no_change",
        budget: int = 3,
        n_random: int = 20,
        channel_names=None,
        seed: int = 0,
    ):
        """
        sensitivity: threshold = median + sensitivity * robust_std of the warm-up
            score profile.  Lower = more alarms (faster, more false alarms).
        threshold: set the threshold directly instead (skips calibration).
        confirm: boundaries to wait after a crossing before picking the peak
            (default window // 2).
        recalibrate: after each event, adapt the detector's noise scale to
            this many post-change samples (default 6 x window; 0 disables).
            Alarms are paused meanwhile.  Needed because a variance or
            frequency change makes a channel permanently noisier.
        """
        if warmup < 4 * window:
            raise ValueError("warmup should be at least 4 x window")
        self.window = window
        self.warmup = warmup
        self.sensitivity = sensitivity
        self.fixed_threshold = threshold
        self.confirm = window // 2 if confirm is None else confirm
        self.recalibrate = 6 * window if recalibrate is None else recalibrate
        self.explain = explain
        self.method, self.baseline, self.budget, self.n_random = method, baseline, budget, n_random
        self.channel_names = list(channel_names) if channel_names is not None else None
        self.seed = seed
        kw = dict(detector_kwargs or {})
        if detector_kind == "window_stat":
            kw.setdefault("sigma_pooling", 0.5)  # stabler noise scales from a short warm-up
        self.detector_kind, self.detector_kwargs = detector_kind, kw
        self.detector = make_detector(detector_kind, window=window, seed=seed, **kw)
        self.h = self.detector.smoothing // 2
        self.lag = window + self.h                     # look-ahead needed to score a boundary
        self._keep = max(3 * window + 2 * self.h + self.confirm, self.recalibrate + self.lag) + 2
        self.reset()

    # ----------------------------------------------------------------- state
    def reset(self) -> None:
        self.t = 0                      # number of samples seen
        self.ready = False
        self.threshold: float | None = None
        self.calibration: dict = {}
        self._raw: deque = deque()      # raw rows, global index self._start + i
        self._start = 0
        self._scores: dict[int, float] = {}
        self._pending: int | None = None
        self._refractory_until = -1
        self._recal_at: tuple[int, int] | None = None  # (start, end) of re-calibration data
        self.n_adaptations = 0
        self.events: list[StreamEvent] = []

    @property
    def status(self) -> str:
        if not self.ready:
            return "warming up"
        if self._recal_at is not None:
            return "adapting to new regime"
        return "monitoring"

    def standardize(self, X):
        """Standardise raw rows with the fitted detector (for display)."""
        return self.detector.standardize(X)

    @property
    def last_scored(self) -> int:
        return self.t - self.lag

    def scores(self) -> tuple[np.ndarray, np.ndarray]:
        """(boundary indices, scores) still in memory."""
        if not self._scores:
            return np.array([], int), np.array([])
        k = np.array(sorted(self._scores))
        return k, np.array([self._scores[i] for i in k])

    # ------------------------------------------------------------ ingestion
    def update(self, x) -> StreamEvent | None:
        """Feed one sample (1-D array of channel values). Returns an event or None."""
        x = np.asarray(x, dtype=float).ravel()
        if self.channel_names is None:
            self.channel_names = [f"ch{j}" for j in range(len(x))]
        self._raw.append(x)
        self.t += 1
        if not self.ready:
            if self.t == self.warmup:
                self._calibrate(np.array(self._raw))
            return None
        if self._recal_at is not None and self.t >= self._recal_at[1]:
            self.detector.adapt(self._window(*self._recal_at))
            self.n_adaptations += 1
            self._recal_at = None
        self._trim()
        b = self.last_scored
        X = self._window(b - self.lag, b + self.lag)
        Z = self.detector.standardize(X)
        s = self.detector.score(Z, self.lag)
        self._scores[b] = s
        return self._alarm_logic(b, s)

    def process(self, X):
        """Feed many rows; yields events as they are raised."""
        for row in np.asarray(X, dtype=float):
            ev = self.update(row)
            if ev is not None:
                yield ev

    # ------------------------------------------------------------- internals
    def _window(self, a: int, b: int) -> np.ndarray:
        """Raw rows with global indices [a, b)."""
        lo, hi = a - self._start, b - self._start
        if lo < 0 or hi > len(self._raw):
            raise RuntimeError("requested data no longer in the buffer")
        return np.array([self._raw[i] for i in range(lo, hi)])

    def _trim(self) -> None:
        while len(self._raw) > self._keep:
            self._raw.popleft()
            self._start += 1
        cutoff = self.t - 4 * self._keep
        for k in [k for k in self._scores if k < cutoff]:
            del self._scores[k]

    def _calibrate(self, W: np.ndarray) -> None:
        """Fit on the warm-up; set the threshold from *out-of-sample* scores.

        Two-fold cross-fitting: a detector fitted on one half of the warm-up
        scores the other half (and vice versa), so the threshold already
        reflects how much the calibration itself is off on unseen data.
        """
        half = len(W) // 2
        profs = []
        if self.fixed_threshold is None and half >= 3 * self.window:
            for fit_part, score_part in ((W[:half], W[half:]), (W[half:], W[:half])):
                d = make_detector(self.detector_kind, window=self.window, seed=self.seed,
                                  **self.detector_kwargs).fit(fit_part)
                p = d.smoothed_profile(d.standardize(score_part))
                profs.append(p[np.isfinite(p)])
        self.detector.fit(W)
        if not profs:
            p = self.detector.smoothed_profile(self.detector.standardize(W))
            profs = [p[np.isfinite(p)]]
        prof = np.concatenate(profs)
        med = float(np.median(prof))
        rstd = float(1.4826 * np.median(np.abs(prof - med))) or float(np.std(prof)) or 1.0
        self.threshold = (self.fixed_threshold if self.fixed_threshold is not None
                          else med + self.sensitivity * rstd)
        self.calibration = {"median": med, "robust_std": rstd, "max_calibration_score": float(prof.max())}
        self.ready = True

    def _alarm_logic(self, b: int, s: float) -> StreamEvent | None:
        if self._pending is None:
            if s > self.threshold and b > self._refractory_until:
                self._pending = b
            return None
        if b - self._pending < self.confirm:
            return None
        start = self._pending
        self._pending = None
        cand = [i for i in range(start - self.confirm, b + 1) if i in self._scores]
        tau = max(cand, key=self._scores.__getitem__)
        self._refractory_until = tau + self.window
        if self.recalibrate:
            self._recal_at = (tau, tau + self.recalibrate)
            self._refractory_until = tau + self.recalibrate
        ev = StreamEvent(tau=tau, detected_at=self.t, score=self._scores[tau], threshold=self.threshold)
        if self.explain:
            ev.offset, ev.explanation = self._explain(tau)
        self.events.append(ev)
        return ev

    def _explain(self, tau: int) -> tuple[int, ChangeExplanation]:
        a = max(self._start, tau - 2 * self.window - self.h)
        X = self._window(a, self.t)
        return a, explain_change(X, detector=self.detector, tau=tau - a, method=self.method,
                              baseline=self.baseline, budget=self.budget, n_random=self.n_random,
                              channel_names=self.channel_names, seed=self.seed)


def match_events(events, true_taus, tol: int) -> dict:
    """Greedy one-to-one matching of alarms to true changes within ``tol``.

    Returns hits (event, true index) pairs, misses and false alarms.
    """
    true_taus = list(true_taus)
    used, hits, false_alarms = set(), [], []
    for ev in events:
        best, dist = None, tol + 1
        for i, tt in enumerate(true_taus):
            d = abs(ev.tau - tt)
            if i not in used and d <= tol and d < dist:
                best, dist = i, d
        if best is None:
            false_alarms.append(ev)
        else:
            used.add(best)
            hits.append((ev, best))
    misses = [i for i in range(len(true_taus)) if i not in used]
    return {"hits": hits, "misses": misses, "false_alarms": false_alarms}
