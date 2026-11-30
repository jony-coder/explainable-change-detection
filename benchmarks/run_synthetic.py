"""Synthetic benchmark with ground truth.

For every case: detect the boundary, explain the detector score at the
*detected* boundary, and evaluate

* detection    - |detected - true| boundary, hit rate within `tol` samples
* faithfulness - deletion / insertion effect of the top-k channels minus the
                 mean of 30 random orderings (model and boundary held fixed)
* agreement    - precision@k of the ranking against the truly affected
                 channels, at the detected and at the true ("oracle") boundary
* completeness - IG attribution sum vs. s(Z) - s(B)

Detector variants (choose with --variants, default: all available):
  lse          window statistics, smooth-max aggregation (default detector)
  mean         window statistics, mean aggregation
  contrastive  contrastive CNN encoder, trained per recording (needs PyTorch)

Usage:  python benchmarks/run_synthetic.py --cases 25 --out results
        python benchmarks/run_synthetic.py --variants contrastive --cases 5   # quick check
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from xcd import CHANGE_TYPES, attribute, make_baseline, make_detector, make_synthetic_case, torch_available
from xcd.faithfulness import evaluate_ranking, precision_at_k

# key -> (label, detector kind, constructor kwargs)
VARIANTS = {
    "lse": ("window-stat smooth-max", "window_stat", dict(aggregation="lse")),
    "mean": ("window-stat mean", "window_stat", dict(aggregation="mean")),
    "contrastive": ("contrastive CNN", "contrastive", dict()),
}
METHODS = [("ig", "signed"), ("ig", "abs"), ("gxi", "signed"), ("occlusion", "signed")]
BASELINES = ["no_change", "zeros"]


def run(n_cases: int, window: int, tol: int, n_random: int, variants: list[str], epochs: int) -> pd.DataFrame:
    rows = []
    total = len(CHANGE_TYPES) * n_cases
    for i, (change_type, seed) in enumerate(itertools.product(CHANGE_TYPES, range(n_cases)), start=1):
        print(f"\r  recording {i}/{total}", end="", file=sys.stderr, flush=True)
        case = make_synthetic_case(change_type=change_type, seed=seed)
        k = len(case.affected)
        for key in variants:
            vname, kind, vkw = VARIANTS[key]
            if kind == "contrastive":
                vkw = {**vkw, "epochs": epochs}
            t0 = time.perf_counter()
            det = make_detector(kind, window=window, seed=seed, **vkw).fit(case.X)
            fit_s = time.perf_counter() - t0
            Z = det.standardize(case.X)
            tau = det.select_boundary(Z)
            err = abs(tau - case.tau)
            for (method, how), baseline in itertools.product(METHODS, BASELINES):
                a = attribute(det, Z, tau, method=method, baseline=baseline, how=how)
                B = make_baseline(Z, tau, det.window, baseline)
                f = evaluate_ranking(det, Z, B, tau, a.ranking, k=k, n_random=n_random,
                                     seed=seed, curves=False)
                a_true = attribute(det, Z, case.tau, method=method, baseline=baseline, how=how)
                rows.append(dict(
                    change_type=change_type, seed=seed, variant=vname,
                    method=f"{method}-{how}" if method == "ig" else method, baseline=baseline,
                    loc_error=err, hit=err <= tol,
                    deletion_adv=f.deletion_advantage, insertion_adv=f.insertion_advantage,
                    deletion_p=f.deletion_p, insertion_p=f.insertion_p,
                    p_at_k=precision_at_k(a.ranking, case.affected),
                    p_at_k_oracle=precision_at_k(a_true.ranking, case.affected),
                    completeness_gap=a.completeness_gap if method == "ig" else np.nan,
                    fit_seconds=fit_s,
                ))
    print(file=sys.stderr)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, tol: int, k_chance: float) -> str:
    out = []
    ig = df[(df.method == "ig-signed") & (df.baseline == "no_change")]
    h2h = ig.groupby("variant").agg(
        hit_rate=("hit", "mean"), median_error=("loc_error", "median"),
        deletion_adv=("deletion_adv", "mean"), insertion_adv=("insertion_adv", "mean"),
        share_p_below_0_05=("deletion_p", lambda p: float(np.mean(p < 0.05))),
        p_at_k=("p_at_k", "mean"), p_at_k_oracle=("p_at_k_oracle", "mean"),
        completeness_gap_median=("completeness_gap", "median"),
        fit_seconds=("fit_seconds", "mean"),
    )
    out.append("### Head-to-head: detectors (IG signed, reference no_change, all change types)\n")
    out.append(f"hit = boundary within {tol} samples; chance level for precision@k is {k_chance:.2f}.\n")
    cg = h2h.pop("completeness_gap_median").map(lambda v: f"{v:.1e}")
    h2h = h2h.round(3).astype(object).map(lambda v: f"{v:g}" if isinstance(v, float) else v)
    h2h["completeness_gap_median"] = cg
    out.append(h2h.to_markdown(disable_numparse=True))
    out.append("\n")
    det = (df[(df.method == "ig-signed") & (df.baseline == "no_change")]
           .groupby(["variant", "change_type"])
           .agg(median_error=("loc_error", "median"), hit_rate=("hit", "mean")))
    out.append(f"### Detection (hit = within {tol} samples of the true boundary)\n")
    out.append(det.round(2).to_markdown())

    main = df[df.baseline == "no_change"]
    tab = (main.groupby(["variant", "method"])
           .agg(deletion_adv=("deletion_adv", "mean"), insertion_adv=("insertion_adv", "mean"),
                share_p_below_0_05=("deletion_p", lambda p: float(np.mean(p < 0.05))),
                p_at_k=("p_at_k", "mean"), p_at_k_oracle=("p_at_k_oracle", "mean")))
    out.append("\n\n### Explanation quality (reference: no_change, k = number of affected channels)\n")
    out.append(f"Chance level for precision@k is {k_chance:.2f}.\n")
    out.append(tab.round(2).to_markdown())

    by_type = (main[main.method == "ig-signed"].groupby(["variant", "change_type"])
               .agg(deletion_adv=("deletion_adv", "mean"), insertion_adv=("insertion_adv", "mean"),
                    p_at_k=("p_at_k", "mean"), p_at_k_oracle=("p_at_k_oracle", "mean")))
    out.append("\n\n### IG (signed) by change type\n")
    out.append(by_type.round(2).to_markdown())

    base = (df[df.method == "ig-signed"].groupby(["variant", "baseline"])
            .agg(deletion_adv=("deletion_adv", "mean"), insertion_adv=("insertion_adv", "mean"),
                 p_at_k=("p_at_k", "mean")))
    out.append("\n\n### Sensitivity to the reference input (IG signed)\n")
    out.append(base.round(2).to_markdown())

    cg = df.loc[df.method.str.startswith("ig"), "completeness_gap"]
    out.append(f"\n\nIG completeness gap: median {cg.median():.1e}, 95th percentile {cg.quantile(0.95):.1e}.\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=25, help="cases per change type")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--tol", type=int, default=25)
    ap.add_argument("--n-random", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--variants", default=None,
                    help="comma list from: " + ",".join(VARIANTS) + " (default: all available)")
    ap.add_argument("--epochs", type=int, default=30, help="contrastive training epochs")
    a = ap.parse_args()
    if a.variants:
        variants = [v.strip() for v in a.variants.split(",")]
        bad = [v for v in variants if v not in VARIANTS]
        if bad:
            ap.error(f"unknown variants {bad}")
        if "contrastive" in variants and not torch_available():
            ap.error('contrastive needs PyTorch: python -m pip install -e ".[torch]"')
    else:
        variants = [v for v in VARIANTS if v != "contrastive" or torch_available()]
        if "contrastive" not in variants:
            print("PyTorch not installed: skipping the contrastive detector.", file=sys.stderr)
    t0 = time.time()
    df = run(a.cases, a.window, a.tol, a.n_random, variants, a.epochs)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "synthetic_results.csv", index=False)
    n_ch = make_synthetic_case().X.shape[1]
    text = (f"# Synthetic benchmark\n\n{a.cases} cases x {len(CHANGE_TYPES)} change types "
            f"= {a.cases * len(CHANGE_TYPES)} recordings, {n_ch} channels, 3 affected, "
            f"window {a.window}, {a.n_random} random orderings. Detectors: "
            f"{', '.join(VARIANTS[v][0] for v in variants)}"
            + (f" (contrastive: {a.epochs} epochs)" if "contrastive" in variants else "")
            + f". Runtime {time.time() - t0:.0f} s.\n\n"
            + summarise(df, a.tol, 3 / n_ch))
    (a.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
