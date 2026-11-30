"""Streaming benchmark: detect and explain changes as data arrives.

Each stream has 3,000 samples, 20 channels, a 600-sample change-free warm-up
and 4 changes at known times (random types, 3 random channels each).  An
alarm counts as a hit if its estimated change time is within ``tol`` samples
of a true change (one-to-one matching).

Reported:
* recall, precision, false alarms per 1,000 post-warm-up samples
* detection delay  = alarm time - true change time (in samples)
* localisation error of the estimated change time
* explanation quality per hit: precision@3 vs the truly changed channels,
  IG deletion advantage over 30 random orderings
* throughput (samples per second, including explanations)

Usage:  python benchmarks/run_streaming.py --streams 25 --out results
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from xcd.data import make_synthetic_stream
from xcd.faithfulness import precision_at_k
from xcd.streaming import StreamingExplainer, match_events


def run_stream(seed: int, sensitivity: float, tol: int, explain: bool, n_random: int):
    case = make_synthetic_stream(seed=seed)
    se = StreamingExplainer(sensitivity=sensitivity, explain=explain, n_random=n_random,
                            channel_names=case.channel_names, seed=seed)
    t0 = time.perf_counter()
    events = list(se.process(case.X))
    secs = time.perf_counter() - t0
    m = match_events(events, case.meta["taus"], tol)
    rows = []
    for i, tau in enumerate(case.meta["taus"]):
        hit = next((ev for ev, j in m["hits"] if j == i), None)
        row = dict(seed=seed, sensitivity=sensitivity, change_type=case.meta["types"][i],
                   true_tau=tau, detected=hit is not None)
        if hit is not None:
            row.update(delay=hit.detected_at - tau, loc_error=abs(hit.tau - tau))
            if hit.explanation is not None:
                row.update(p_at_k=precision_at_k(hit.explanation.attribution.ranking, case.meta["affected"][i]),
                           deletion_adv=hit.explanation.faithfulness.deletion_advantage,
                           deletion_p=hit.explanation.faithfulness.deletion_p)
        rows.append(row)
    stream = dict(seed=seed, sensitivity=sensitivity, events=len(events), hits=len(m["hits"]),
                  false_alarms=len(m["false_alarms"]), samples_after_warmup=len(case.X) - se.warmup,
                  seconds=secs, samples_per_second=len(case.X) / secs)
    return rows, stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=25)
    ap.add_argument("--sensitivities", default="4,6,8")
    ap.add_argument("--tol", type=int, default=50)
    ap.add_argument("--n-random", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    sens = [float(x) for x in a.sensitivities.split(",")]
    default = 6.0 if 6.0 in sens else sens[0]

    t0 = time.time()
    changes, streams = [], []
    for s in sens:
        for seed in range(a.streams):
            print(f"\r  sensitivity {s:g}: stream {seed + 1}/{a.streams}", end="", file=sys.stderr, flush=True)
            r, st = run_stream(seed, s, a.tol, explain=(s == default), n_random=a.n_random)
            changes += r
            streams.append(st)
    print(file=sys.stderr)
    ch, stdf = pd.DataFrame(changes), pd.DataFrame(streams)
    a.out.mkdir(parents=True, exist_ok=True)
    ch.to_csv(a.out / "streaming_changes.csv", index=False)
    stdf.to_csv(a.out / "streaming_streams.csv", index=False)

    g = stdf.groupby("sensitivity")
    sweep = pd.DataFrame({
        "recall": ch.groupby("sensitivity").detected.mean(),
        "precision": g.hits.sum() / g.events.sum(),
        "false_alarms_per_1000": 1000 * g.false_alarms.sum() / g.samples_after_warmup.sum(),
        "median_delay": ch.groupby("sensitivity").delay.median(),
        "median_loc_error": ch.groupby("sensitivity").loc_error.median(),
    })
    d = ch[ch.sensitivity == default]
    by_type = d.groupby("change_type").agg(
        recall=("detected", "mean"), median_delay=("delay", "median"),
        p_at_3=("p_at_k", "mean"), deletion_adv=("deletion_adv", "mean"))
    hits = d[d.detected]
    sd = stdf[stdf.sensitivity == default]
    text = "\n".join([
        "# Streaming benchmark\n",
        f"{a.streams} streams x 3,000 samples, 20 channels, 600-sample warm-up, 4 changes per stream "
        f"({a.streams * 4} changes), 3 affected channels per change. Hit = estimated change time within "
        f"{a.tol} samples. Runtime {time.time() - t0:.0f} s.\n",
        "### Sensitivity sweep (detection only)\n",
        sweep.round(3).to_markdown(),
        f"\n\n### Default sensitivity {default:g}: by change type (with explanations)\n",
        "Chance level for precision@3 is 0.15.\n",
        by_type.round(2).to_markdown(),
        f"\n\nExplanations of detected changes: precision@3 {hits.p_at_k.mean():.2f}, "
        f"IG deletion advantage {hits.deletion_adv.mean():+.2f}, "
        f"{(hits.deletion_p < 0.05).mean():.0%} significant at p < 0.05.\n",
        f"Throughput incl. explanations: median {sd.samples_per_second.median():.0f} samples/s "
        f"on this machine.\n",
    ])
    (a.out / "streaming_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
