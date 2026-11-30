"""Command line: ``xcd explain data.csv`` or ``xcd demo``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import CHANGE_TYPES, load_csv, load_skab, make_synthetic_case
from .pipeline import explain_change


def _report(exp, out: Path | None, true_tau=None, true_channels=None) -> dict:
    summary = exp.summary()
    if true_tau is not None:
        summary["true_boundary"] = int(true_tau)
        summary["localisation_error"] = int(abs(exp.tau - true_tau))
    if true_channels is not None:
        from .faithfulness import precision_at_k

        summary["precision_at_k_vs_truth"] = precision_at_k(exp.attribution.ranking, true_channels)
    if out:
        from . import plotting

        out.mkdir(parents=True, exist_ok=True)
        plotting.plot_profile(exp, true_tau).savefig(out / "profile.png", dpi=150, bbox_inches="tight")
        plotting.plot_top_signals(exp, true_channels=true_channels).savefig(out / "top_signals.png", dpi=150)
        plotting.plot_faithfulness(exp).savefig(out / "faithfulness.png", dpi=150)
        exp.top_channels(10).to_csv(out / "top_channels.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="xcd", description="Explainable change detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--window", type=int, default=50)
        sp.add_argument("--detector", choices=["window_stat", "contrastive"], default="window_stat")
        sp.add_argument("--epochs", type=int, default=30, help="training epochs (contrastive only)")
        sp.add_argument("--method", choices=["ig", "gxi", "occlusion"], default="ig")
        sp.add_argument("--baseline", choices=["no_change", "zeros"], default="no_change")
        sp.add_argument("--budget", type=int, default=5)
        sp.add_argument("--out", type=Path, default=None, help="folder for figures + JSON report")

    e = sub.add_parser("explain", help="explain the main change in a CSV file")
    e.add_argument("csv", type=Path)
    e.add_argument("--skab", action="store_true", help="file is from the SKAB benchmark")
    e.add_argument("--time-col", default=None)
    common(e)

    d = sub.add_parser("demo", help="run on a synthetic case with known ground truth")
    d.add_argument("--change-type", choices=CHANGE_TYPES, default="mean_shift")
    d.add_argument("--seed", type=int, default=0)
    common(d)

    s = sub.add_parser("stream", help="online detection: replay a CSV, read rows from stdin, or simulate")
    s.add_argument("source", nargs="?", default=None,
                   help="CSV file, '-' for stdin (header line first), or omit for a synthetic stream")
    s.add_argument("--sep", default=",")
    s.add_argument("--window", type=int, default=50)
    s.add_argument("--warmup", type=int, default=600)
    s.add_argument("--sensitivity", type=float, default=6.0)
    s.add_argument("--budget", type=int, default=3)
    s.add_argument("--rate", type=float, default=0.0, help="samples per second to simulate (0 = as fast as possible)")
    s.add_argument("--seed", type=int, default=0)

    a = p.parse_args(argv)
    if a.cmd == "stream":
        return _stream(a)
    if a.cmd == "explain":
        case = load_skab(a.csv) if a.skab else load_csv(a.csv, time_col=a.time_col)
    else:
        case = make_synthetic_case(change_type=a.change_type, seed=a.seed)
    kw = {"epochs": a.epochs} if a.detector == "contrastive" else {}
    exp = explain_change(case.X, window=a.window, method=a.method, baseline=a.baseline,
                         budget=a.budget, channel_names=case.channel_names,
                         detector_kind=a.detector, detector_kwargs=kw)
    summary = _report(exp, a.out, case.tau, case.affected)
    print(json.dumps(summary, indent=2, default=lambda x: float(x) if np.isscalar(x) else str(x)))
    return 0


def _rows_from_stdin(sep: str):
    import sys

    header = sys.stdin.readline().strip().split(sep)
    yield header
    for line in sys.stdin:
        line = line.strip()
        if line:
            yield [float(v) for v in line.split(sep)]


def _stream(a) -> int:
    import time

    from .data import make_synthetic_stream
    from .streaming import StreamingExplainer, match_events

    truth = None
    if a.source == "-":
        rows = _rows_from_stdin(a.sep)
        names = next(rows)
    elif a.source:
        case = load_csv(a.source, sep=a.sep)
        rows, names = iter(case.X), case.channel_names
    else:
        case = make_synthetic_stream(seed=a.seed, warmup=a.warmup)
        rows, names, truth = iter(case.X), case.channel_names, case.meta

    se = StreamingExplainer(window=a.window, warmup=a.warmup, sensitivity=a.sensitivity,
                            budget=a.budget, channel_names=names, seed=a.seed)
    log = lambda d: print(json.dumps(d, default=float), flush=True)  # noqa: E731
    log({"status": "warming up", "warmup": a.warmup, "channels": len(names)})
    for row in rows:
        ev = se.update(row)
        if se.t == a.warmup:
            log({"status": "monitoring", "sample": se.t, "threshold": se.threshold})
        if ev is not None:
            log({"alarm": len(se.events), "sample": se.t, **ev.as_dict()})
        if a.rate > 0:
            time.sleep(1.0 / a.rate)
    end = {"status": "finished", "samples": se.t, "alarms": len(se.events)}
    if truth:
        m = match_events(se.events, truth["taus"], 2 * a.window)
        end.update(true_changes=truth["taus"], caught=len(m["hits"]), missed=len(m["misses"]),
                   false_alarms=len(m["false_alarms"]))
    log(end)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
