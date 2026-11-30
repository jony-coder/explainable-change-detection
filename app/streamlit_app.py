"""Interactive dashboard: detect a change, explain it, and check the explanation.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from xcd import CHANGE_TYPES, DETECTORS, explain_change, load_csv, make_synthetic_case, torch_available
from xcd import plotting
from xcd.diagnostics import DIAGNOSTIC_COLUMNS
from xcd.faithfulness import precision_at_k

st.set_page_config(page_title="Explainable Change Detection", layout="wide")
st.title("Explainable Change Detection")
st.caption(
    "Where did a multichannel signal change, which channels drive the detector's score, "
    "is that explanation faithful - and what actually happened in those signals?"
)

with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Synthetic (known ground truth)", "Upload CSV"])
    case = None
    if source.startswith("Synthetic"):
        change_type = st.selectbox("Injected change", CHANGE_TYPES)
        n_channels = st.slider("Channels", 6, 60, 20)
        n_affected = st.slider("Affected channels", 1, 6, 3)
        strength = st.slider("Change strength", 0.25, 2.0, 1.0, 0.25)
        seed = st.number_input("Seed", 0, 10_000, 0)
        case = make_synthetic_case(n_channels=n_channels, n_affected=n_affected,
                                   change_type=change_type, strength=strength, seed=int(seed))
    else:
        up = st.file_uploader("Wide CSV: one numeric column per channel", type=["csv"])
        sep = st.selectbox("Separator", [",", ";", "\t"], format_func=repr)
        if up is not None:
            case = load_csv(io.StringIO(up.getvalue().decode("utf-8")), sep=sep)

    st.header("Detector")
    detector_kind = st.selectbox("Detector", list(DETECTORS), format_func=DETECTORS.get)
    epochs = 30
    if detector_kind == "contrastive":
        if not torch_available():
            st.error('PyTorch is not installed. Run: python -m pip install -e ".[torch]"')
            st.stop()
        epochs = st.slider("Training epochs", 5, 80, 30, 5)
        st.caption("Trained self-supervised on this recording (InfoNCE). Takes a few seconds.")
    window = st.slider("Window (samples per side)", 10, 200, 50, 5)

    st.header("Explanation")
    method = st.selectbox("Attribution method", ["ig", "gxi", "occlusion"],
                          format_func={"ig": "Integrated Gradients", "gxi": "Gradient x Input",
                                       "occlusion": "Occlusion"}.get)
    baseline = st.selectbox("Reference input", ["no_change", "zeros"])
    budget = st.slider("Feature budget k", 1, 10, 3)

if case is None:
    st.info("Upload a CSV or choose the synthetic source to start.")
    st.stop()

if len(case.X) < 2 * window + 1:
    st.error(f"Series has {len(case.X)} samples - too short for a window of {window}.")
    st.stop()


@st.cache_resource(show_spinner="Training / detecting / explaining...", max_entries=8)
def run(X, names, window, method, baseline, budget, detector_kind, epochs):
    kw = {"epochs": epochs} if detector_kind == "contrastive" else {}
    return explain_change(X, window=window, method=method, baseline=baseline, budget=budget,
                          channel_names=list(names), detector_kind=detector_kind, detector_kwargs=kw)


exp = run(case.X, tuple(case.channel_names), window, method, baseline, budget, detector_kind, epochs)
st.caption(f"Detector: **{DETECTORS[detector_kind]}**")
f = exp.faithfulness

c1, c2, c3, c4 = st.columns(4)
c1.metric("Detected boundary", exp.tau,
          None if case.tau is None else f"{exp.tau - case.tau:+d} vs truth", delta_color="off")
c2.metric(f"Deletion vs random (k={f.k})", f"{f.deletion:.2f}", f"{f.deletion_advantage:+.2f}")
c3.metric(f"Insertion vs random (k={f.k})", f"{f.insertion:.2f}", f"{f.insertion_advantage:+.2f}")
if case.affected is not None:
    c4.metric(f"Precision@{len(case.affected)} vs truth",
              f"{precision_at_k(exp.attribution.ranking, case.affected):.2f}")
else:
    c4.metric("Completeness gap", f"{exp.attribution.completeness_gap:.1e}")

st.pyplot(plotting.plot_profile(exp, case.tau))

left, right = st.columns([3, 2])
with left:
    st.subheader("Top-ranked signals around the boundary")
    st.pyplot(plotting.plot_top_signals(exp, k=min(4, budget + 1), true_channels=case.affected))
with right:
    st.subheader("Channel contributions")
    st.pyplot(plotting.plot_attribution_bars(exp))

st.subheader("What changed in each top channel?")
st.dataframe(exp.top_channels(min(10, exp.Z.shape[1])).round(3), use_container_width=True)
with st.expander("How to read the diagnostics"):
    st.table(pd.DataFrame.from_dict(DIAGNOSTIC_COLUMNS, orient="index", columns=["meaning"]))

st.subheader("Is the explanation faithful to the model?")
st.pyplot(plotting.plot_faithfulness(exp))
st.caption(
    f"Removing the top-{f.k} channels removes {f.deletion:.0%} of the change score "
    f"(random orderings: {f.random_deletion_mean:.0%}, empirical p = {f.deletion_p:.3f}). "
    f"Restoring them recovers {f.insertion:.0%} (random: {f.random_insertion_mean:.0%}). "
    f"IG completeness gap: {exp.attribution.completeness_gap:.1e}."
)

loss = getattr(exp.detector, "loss_history_", None)
if loss:
    with st.expander("Contrastive training loss"):
        st.line_chart({"InfoNCE loss": loss})
        st.caption("Should fall and flatten. If it stays flat, try more epochs.")

st.download_button("Download report (JSON)", pd.Series(exp.summary()).to_json(indent=2),
                   file_name="xcd_report.json")
