"""Live page: data streams in, changes are detected and explained as they happen."""

from __future__ import annotations

import io
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from xcd import load_csv, plotting
from xcd.data import CHANGE_TYPES, make_synthetic_stream
from xcd.faithfulness import precision_at_k
from xcd.streaming import StreamingExplainer, match_events

st.set_page_config(page_title="Live stream - Explainable Change Detection", layout="wide")
st.title("Live stream")
st.caption("Samples arrive one by one. The detector warms up, then watches for changes, raises an alarm "
           "and explains each one - which channels drove it, whether that is faithful, and what changed.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Stream")
    source = st.radio("Source", ["Synthetic stream (known changes)", "Replay a CSV"])
    up = None
    if source.startswith("Synthetic"):
        n_changes = st.slider("Changes in the stream", 1, 5, 4)
        strength = st.slider("Change strength", 0.5, 2.0, 1.0, 0.25)
        seed = st.number_input("Seed", 0, 10_000, 0)
    else:
        up = st.file_uploader("Wide CSV: one numeric column per channel", type=["csv"])
        sep = st.selectbox("Separator", [",", ";", "\t"], format_func=repr)

    st.header("Detector")
    window = st.slider("Window", 20, 100, 50, 5)
    warmup = st.slider("Warm-up samples", 4 * window, 1200, max(600, 4 * window), 50)
    sensitivity = st.slider("Sensitivity (threshold in robust SDs)", 3.0, 12.0, 6.0, 0.5,
                            help="Lower = faster alarms but more false alarms.")
    budget = st.slider("Channels to explain (k)", 1, 6, 3)

    st.header("Speed")
    chunk = st.slider("Samples per update", 1, 60, 15)
    delay = st.slider("Pause between updates (s)", 0.0, 1.0, 0.1, 0.05)
    view = st.slider("Samples shown", 200, 1500, 600, 100)

# ------------------------------------------------------------ stream setup
config = (source, window, warmup, sensitivity, budget,
          (n_changes, strength, int(seed)) if source.startswith("Synthetic") else (getattr(up, "name", None),))

if source.startswith("Synthetic"):
    case = make_synthetic_stream(n_changes=n_changes, strength=strength, seed=int(seed), warmup=warmup,
                                 length=max(3000, warmup + n_changes * 450 + 200), change_types=CHANGE_TYPES)
    truth = case.meta
else:
    if up is None:
        st.info("Upload a CSV to replay it as a live stream.")
        st.stop()
    case = load_csv(io.StringIO(up.getvalue().decode("utf-8")), sep=sep)
    truth = None
    if len(case.X) <= warmup + 2 * window:
        st.error(f"The file has {len(case.X)} rows - too short for a {warmup}-sample warm-up.")
        st.stop()

S = st.session_state
if S.get("config") != config:
    S.config = config
    S.se = StreamingExplainer(window=window, warmup=warmup, sensitivity=sensitivity, budget=budget,
                              channel_names=case.channel_names, n_random=20)
    S.pos, S.running, S.figs = 0, False, {}

c1, c2, c3 = st.columns([1, 1, 4])
if c1.button("Pause" if S.running else ("Start" if S.pos == 0 else "Resume"), type="primary"):
    S.running = not S.running
    st.rerun()
if c2.button("Reset"):
    S.config = None
    st.rerun()

# ------------------------------------------------------------- advance it
se: StreamingExplainer = S.se
X = case.X
if S.running and S.pos < len(X):
    for row in X[S.pos: S.pos + chunk]:
        ev = se.update(row)
        if ev is not None and ev.explanation is not None:
            true_ch = None
            if truth:
                m = match_events([ev], truth["taus"], 2 * window)
                if m["hits"]:
                    true_ch = truth["affected"][m["hits"][0][1]]
            fig = plotting.plot_top_signals(ev.explanation, k=min(budget, 4), true_channels=true_ch,
                                            offset=ev.offset)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
            plt.close(fig)
            S.figs[ev.tau] = buf.getvalue()
    S.pos = min(len(X), S.pos + chunk)
    if S.pos >= len(X):
        S.running = False

# ------------------------------------------------------------------ render
pos = S.pos
m1, m2, m3, m4 = st.columns(4)
m1.metric("Sample", f"{pos:,} / {len(X):,}")
m2.metric("Status", se.status if pos else "stopped")
m3.metric("Alarms", len(se.events))
m4.metric("Threshold", "-" if se.threshold is None else f"{se.threshold:.1f}")

start = max(0, pos - view)
if pos > 1:
    recent = X[start:pos]
    Zr = se.standardize(recent) if se.ready else (recent - recent.mean(0)) / (recent.std(0) + 1e-9)
    k, v = se.scores()
    fig = plotting.plot_live(Zr, start, k, v, se.threshold, se.events,
                             truth["taus"][:sum(t < pos for t in truth["taus"])] if truth else (),
                             warmup=warmup, channel_names=case.channel_names)
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Press Start to begin streaming.")

if truth and se.events:
    mm = match_events(se.events, [t for t in truth["taus"] if t < pos - se.lag], 2 * window)
    st.caption(f"So far: {len(mm['hits'])} true changes caught, {len(mm['misses'])} missed, "
               f"{len(mm['false_alarms'])} false alarms.")

st.subheader("Alarms (newest first)")
if not se.events:
    st.write("No alarms yet.")
for i, ev in reversed(list(enumerate(se.events, start=1))):
    exp = ev.explanation
    head = f"Alarm {i}: change at sample {ev.tau}, raised at {ev.detected_at} (delay {ev.latency})"
    match = None
    if truth:
        mm = match_events([ev], truth["taus"], 2 * window)
        match = mm["hits"][0][1] if mm["hits"] else None
        head += (f"  ·  true {truth['types'][match]} at {truth['taus'][match]}" if match is not None
                 else "  ·  false alarm")
    with st.expander(head, expanded=(i == len(se.events))):
        if exp is None:
            continue
        f = exp.faithfulness
        a, b, c = st.columns(3)
        a.metric(f"Deletion vs random (k={f.k})", f"{f.deletion:.2f}", f"{f.deletion_advantage:+.2f}")
        b.metric("Empirical p", f"{f.deletion_p:.3f}")
        if match is not None:
            true_ch = truth["affected"][match]
            c.metric(f"Precision@{len(true_ch)} vs truth", f"{precision_at_k(exp.attribution.ranking, true_ch):.2f}")
            st.caption("Truly changed: " + ", ".join(case.channel_names[j] for j in true_ch))
        st.dataframe(exp.top_channels(budget).round(3), use_container_width=True, hide_index=True)
        if ev.tau in S.figs:
            st.image(S.figs[ev.tau])

if S.running:
    time.sleep(delay)
    st.rerun()
elif pos >= len(X) and len(X):
    st.success("Stream finished.")
    if se.events:
        st.download_button("Download alarms (CSV)", pd.DataFrame([e.as_dict() for e in se.events]).to_csv(index=False),
                           file_name="xcd_alarms.csv")

