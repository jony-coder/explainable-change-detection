# Explainable Change Detection (`xcd`)

[![CI](https://github.com/jony-coder/explainable-change-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jony-coder/explainable-change-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**When a model flags a change in a multichannel system, which signals drove that decision, can we trust
the explanation, and what actually happened in those signals?**

`xcd` is a small, tested Python toolkit that answers those three questions for multivariate time series
(service telemetry, industrial sensors, wearables):

1. **Detect** the strongest change boundary with a detector whose score is differentiable.
2. **Explain** the score at that fixed boundary with Integrated Gradients, Gradient×Input or Occlusion.
3. **Test the explanation**: completeness, deletion/insertion against 30 random channel orderings, and,
   on synthetic data, agreement with the truly affected channels.
4. **Describe the signals**: five model-free diagnostics (mean shift, variance, correlation change,
   persistence, wavelet energy) shown next to the ranking.

It works **offline** (a whole recording) and **online**: a streaming engine watches data as it
arrives, raises an alarm within about one window of a change, and explains every alarm on the spot.
It ships as a library, a CLI, a two-page Streamlit dashboard (analysis + live stream) and reproducible
benchmarks.

<p align="center"><img src="docs/img/profile.png" width="85%"></p>
<p align="center"><img src="docs/img/top_signals.png" width="85%"></p>

---

## Quickstart

```bash
git clone https://github.com/jony-coder/explainable-change-detection
cd explainable-change-detection
pip install -e ".[app,dev]"          # add ,torch for the contrastive backend

python examples/quickstart.py        # 5-second tour
xcd demo --change-type variance --out report/   # figures + JSON report
xcd explain my_data.csv --window 50 --out report/
xcd demo --detector contrastive --epochs 30      # learned (PyTorch) detector
streamlit run app/streamlit_app.py   # dashboard; "Live stream" page in the sidebar
xcd stream                           # online mode on a synthetic stream (JSON alarms)
tail -f metrics.csv | xcd stream -   # online mode on live rows from any source
pytest                               # 64 tests (6 need PyTorch)
```

```python
from xcd import explain_change, make_synthetic_case

case = make_synthetic_case(change_type="mean_shift", seed=0)
exp = explain_change(case.X, window=50, method="ig", budget=3, channel_names=case.channel_names)

exp.tau                     # detected boundary
exp.top_channels(5)         # ranked channels + signal diagnostics
exp.faithfulness.as_dict()  # deletion / insertion vs random, empirical p-values
exp.attribution.completeness_gap
```

Docker: `docker build -t xcd . && docker run -p 8501:8501 xcd`

---

## How it works

**Detector** (`WindowStatDetector`). Each window is summarised per channel by its mean, log standard
deviation and log roughness (RMS of first differences). Every coordinate is scaled by its natural
window-to-window variability, estimated robustly (MAD) from the recording. The change profile compares
the left and right windows at each candidate boundary; per-feature squared differences are combined with
a **smooth maximum** (log-sum-exp) so a change in 3 of 20 channels is not averaged away. Every step is
closed-form, so the gradient is exact (verified against finite differences in the tests).

A second, **learned detector** (`ContrastiveDetector`, PyTorch) trains a 1-D CNN window encoder per
recording with a self-supervised InfoNCE contrastive objective (a window and a slightly shifted copy are
positives, other windows are negatives) and uses the cosine distance between embeddings as the change
profile, in the spirit of ClaSS-style self-supervised segmentation. Both detectors share one interface
(`make_detector("window_stat" | "contrastive")`), so every explanation, test, CLI command and the
dashboard's **Detector** dropdown work with either.

**What is explained.** The scalar is the smoothed score at the *selected* boundary, a function of the
whole input. The discrete arg-max that picked the boundary is held fixed. This keeps the explanation
well-defined and honest about its scope.

**Faithfulness.** Deletion replaces the top-k channels with the reference; insertion restores them into the
reference. Both are normalised by `s(Z) − s(B)` and compared with 30 random orderings at the same budget,
with model and boundary fixed; the share of random orderings that do at least as well is an empirical
p-value. See [`docs/methodology.md`](docs/methodology.md) for formulas.

---

## Results (synthetic benchmark with ground truth)

`python benchmarks/run_synthetic.py --cases 25`: 100 recordings (4 change types × 25 seeds), 20
channels, 3 affected, window 50. Full tables: [`results/summary.md`](results/summary.md).

| Detector variant | Boundary within 25 samples (mean shift / variance / frequency / drift) | IG deletion advantage over random (k=3) | Precision@3 vs true channels (chance = 0.15) |
|---|---|---|---|
| Mean aggregation | 68% / 88% / 60% / 36% | +0.32 | 0.50 |
| **Smooth-max (default)** | **88% / 100% / 72% / 52%** | **+0.76** | **0.57** |

Five findings that shaped the design:

1. **Smooth-max aggregation helped both detection and faithfulness.** Hit rates rose for every change
   type, and the IG deletion advantage over random rose from 0.32 to 0.76.
2. **How you aggregate attributions matters as much as which method you use.** Ranking channels by the
   *signed* IG total (the quantity completeness guarantees) beat summing absolute per-timestep values:
   precision@3 at the true boundary 0.70 vs 0.42 for the mean variant; 97% vs 58% of cases significant
   (p < 0.05) on deletion.
3. **Faithful to the model ≠ correct about the world.** Explanations are strongly faithful (+0.76), yet
   precision@3 against ground truth is 0.57: a smooth-max detector really does lean on its single
   strongest channel, and a faithful explanation reports exactly that. The quickstart case shows it:
   IG ranks `svc3_mem` first, but the diagnostics show its mean barely moved (0.92 SD), while the truly
   affected `svc3_lat` shifted 2.08 SD with 56% persistence. **This is why the signal diagnostics sit
   next to the ranking.**
4. **Detection errors propagate into explanations.** Precision@3 for IG is higher when explaining the
   true boundary (0.67) than the detected one (0.57). Boundary timing and explanation quality should be
   evaluated as separate outcomes.
5. **IG is numerically sound here.** Median completeness gap 8.8e-06 (95th percentile 6.2e-05). Both
   constant references (pre-boundary mean and series mean) give identical channel rankings, because the
   window statistics are shift-invariant; a test locks this in.

---

### Learned vs hand-designed detector

`python benchmarks/run_synthetic.py --cases 25` also runs the contrastive CNN when PyTorch is installed
and adds a head-to-head table (detection hit rate, IG faithfulness, precision@k, completeness, fit time).
Results: *to be added after the first full run.*

---

## Online (streaming) mode

<p align="center"><img src="docs/img/live.png" width="85%"></p>

`StreamingExplainer` takes one sample at a time (`update(row)`), so any source can feed it: a CSV
replay, a message queue, a sensor, or `stdin`.

1. **Warm-up** (600 samples): fit the detector and set the alarm threshold from **out-of-sample** scores
   (two-fold cross-fitting), so the threshold already accounts for calibration error. Per-feature noise
   scales are shrunk toward their feature-type median for stability.
2. **Scoring**: each new sample completes the window to the right of boundary `t − window − smoothing/2`,
   which is scored immediately. This fixed look-ahead (55 samples here) is the minimum possible delay.
3. **Alarm**: on a threshold crossing, wait half a window, take the peak as the change time, explain it.
4. **Adapt**: after an alarm, alarms pause for 300 samples while the detector widens its noise scales to
   the new regime (never narrows them). Without this, a variance change makes a channel permanently
   noisier and triggers alarm after alarm.

Memory is bounded: only the last few windows are kept.

**Results** (`python benchmarks/run_streaming.py --streams 25`: 25 streams × 3,000 samples, 100 changes of
random type, 3 of 20 channels each; full tables in [`results/streaming_summary.md`](results/streaming_summary.md)):

| Sensitivity | Changes caught | Alarms that were real | False alarms / 1,000 samples | Median delay (samples) |
|---|---|---|---|---|
| 4 | 77% | 85% | 0.23 | 62 |
| **6 (default)** | **78%** | **95%** | **0.07** | **65** |
| 8 | 70% | 100% | 0 | 66 |

At the default, each alarm is explained on the spot: precision@3 against the truly changed channels is
0.79 (chance 0.15), the IG deletion advantage over random is +0.82, and 97% of explanations are
significant (p < 0.05). Throughput is about 3,000 samples/s including explanations, on one laptop core.

Two design changes made this work, and both came from measuring failures. A short warm-up gave per-feature
noise scales that were off by up to 2×, so false alarms ran at 10 per 1,000 samples; pooling plus
cross-fitted thresholds cut that roughly fourfold. The remaining false alarms clustered after variance and
frequency changes, and upward-only adaptation removed them.

---

## Project layout

```
src/xcd/
  detector.py        WindowStatDetector: exact analytic gradients
  torch_detector.py  ContrastiveDetector: PyTorch, InfoNCE-trained CNN encoder (optional)
  registry.py        make_detector(): one switch for CLI, dashboard and benchmark
  streaming.py       StreamingExplainer: online detection + explanation, bounded memory
  attribution.py     Integrated Gradients, Gradient×Input, Occlusion, references
  faithfulness.py    deletion/insertion vs random orderings, curves, precision@k
  diagnostics.py     mean shift, variance, correlation change, persistence, Haar wavelet energy
  data.py            synthetic recordings + multi-change streams with ground truth; CSV + SKAB loaders
  pipeline.py        explain_change(): one call from data to checked explanation
  plotting.py, cli.py
app/streamlit_app.py dashboard (offline analysis)
app/pages/           live streaming page
benchmarks/          reproducible benchmark → results/
tests/               64 tests: gradient checks, completeness, invariances, streaming, CLI, plots
```

## Limitations and next steps

- Results above are on synthetic data, where ground truth is known. Next: the public
  [SKAB](https://github.com/waico/SKAB) industrial benchmark (loader included) and the
  [TSSB](https://github.com/ermshaua/time-series-segmentation-benchmark) segmentation benchmark.
- One boundary per recording is explained; `select_boundaries()` supports several but the benchmark
  does not evaluate them yet.
- Streaming: changes that arrive during the 300-sample adaptation pause are missed, and the contrastive
  detector is not yet adapted online (it keeps its warm-up training).
- Attribution under strongly correlated channels and distribution shift is an open direction.

## Background

This is an independent, from-scratch reimplementation of ideas from my M.Sc. thesis, *XSS: Explainable
Semantic Segmentation of Multivariate Temporal Data* (Erasmus Mundus CoDaS, Aalto University and
TU Braunschweig, in collaboration with Nokia Bell Labs). It uses no thesis code or data. The detector and
benchmark here are new and evaluated only on public or synthetic data.

## License

MIT © Jahid Hasan Jony
