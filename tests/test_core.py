import json

import numpy as np
import pandas as pd
import pytest

from xcd import (
    CHANGE_TYPES,
    WindowStatDetector,
    attribute,
    explain_change,
    load_csv,
    load_skab,
    make_baseline,
    make_synthetic_case,
    precision_at_k,
    signal_diagnostics,
)
from xcd.diagnostics import haar_detail_energy
from xcd.faithfulness import deletion_insertion, evaluate_ranking


@pytest.fixture(scope="module")
def setup():
    case = make_synthetic_case(seed=4, change_type="mean_shift")
    det = WindowStatDetector(window=40).fit(case.X)
    Z = det.standardize(case.X)
    tau = det.select_boundary(Z)
    return case, det, Z, tau


# ------------------------------------------------------------------ detector
@pytest.mark.parametrize("aggregation", ["lse", "mean"])
@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize("change_type", CHANGE_TYPES)
def test_gradient_matches_finite_differences(aggregation, whiten, change_type):
    case = make_synthetic_case(n_channels=8, length=300, seed=1, change_type=change_type)
    det = WindowStatDetector(window=30, aggregation=aggregation, whiten=whiten).fit(case.X)
    Z = det.standardize(case.X)
    tau = det.select_boundary(Z)
    G = det.grad(Z, tau)
    rng = np.random.default_rng(0)
    a, b = det.receptive_span(tau, len(Z))
    for _ in range(25):
        i, j, h = rng.integers(a, b), rng.integers(Z.shape[1]), 1e-6
        Zp, Zm = Z.copy(), Z.copy()
        Zp[i, j] += h
        Zm[i, j] -= h
        fd = (det.score(Zp, tau) - det.score(Zm, tau)) / (2 * h)
        assert fd == pytest.approx(G[i, j], rel=1e-4, abs=1e-6)


def test_score_equals_smoothed_profile(setup):
    _, det, Z, tau = setup
    sm = det.smoothed_profile(Z)
    for t in (tau, det.window, len(Z) - det.window):
        assert det.score(Z, t) == pytest.approx(sm[t])


def test_gradient_is_zero_outside_receptive_span(setup):
    _, det, Z, tau = setup
    G = det.grad(Z, tau)
    a, b = det.receptive_span(tau, len(Z))
    assert np.all(G[:a] == 0) and np.all(G[b:] == 0)
    assert np.abs(G[a:b]).sum() > 0


def test_detects_clear_mean_shift():
    errs = []
    for seed in range(10):
        case = make_synthetic_case(seed=seed, change_type="mean_shift", strength=1.5)
        det = WindowStatDetector().fit(case.X)
        errs.append(abs(det.select_boundary(det.standardize(case.X)) - case.tau))
    assert np.median(errs) <= 15


def test_select_boundaries_respects_gap(setup):
    _, det, Z, _ = setup
    picks = det.select_boundaries(Z, n=3)
    assert len(picks) == 3
    assert np.all(np.diff(picks) > det.window)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        WindowStatDetector(window=2)
    with pytest.raises(ValueError):
        WindowStatDetector(smoothing=4)
    with pytest.raises(ValueError):
        WindowStatDetector(aggregation="max")
    det = WindowStatDetector(window=50).fit(np.random.default_rng(0).normal(size=(200, 3)))
    with pytest.raises(ValueError):
        det.offsets(10, 200)
    with pytest.raises(RuntimeError):
        WindowStatDetector().standardize(np.zeros((10, 2)))


# --------------------------------------------------------------- attribution
def test_ig_completeness(setup):
    _, det, Z, tau = setup
    for baseline in ("no_change", "zeros"):
        a = attribute(det, Z, tau, method="ig", baseline=baseline, steps=128)
        assert a.completeness_gap < 1e-2


def test_baselines_have_no_change(setup):
    _, det, Z, tau = setup
    for kind in ("no_change", "zeros"):
        B = make_baseline(Z, tau, det.window, kind)
        assert B.shape == Z.shape
        assert det.score(B, tau) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        make_baseline(Z, tau, det.window, "blur")


@pytest.mark.parametrize("method", ["ig", "gxi", "occlusion"])
def test_methods_return_valid_ranking(setup, method):
    _, det, Z, tau = setup
    a = attribute(det, Z, tau, method=method)
    assert a.values.shape == Z.shape
    assert sorted(a.ranking.tolist()) == list(range(Z.shape[1]))


def test_occlusion_matches_single_channel_deletion(setup):
    _, det, Z, tau = setup
    a = attribute(det, Z, tau, method="occlusion")
    j = int(a.ranking[0])
    B = make_baseline(Z, tau, det.window, "no_change")
    Zj = Z.copy()
    Zj[:, j] = B[:, j]
    assert a.channel_scores[j] == pytest.approx(det.score(Z, tau) - det.score(Zj, tau))


def test_ig_finds_affected_channels_at_true_boundary():
    hits = []
    for seed in range(10):
        case = make_synthetic_case(seed=seed, change_type="variance")
        det = WindowStatDetector().fit(case.X)
        Z = det.standardize(case.X)
        hits.append(precision_at_k(attribute(det, Z, case.tau).ranking, case.affected))
    assert np.mean(hits) > 0.5  # chance level is 3/20 = 0.15


# -------------------------------------------------------------- faithfulness
def test_deletion_insertion_endpoints(setup):
    _, det, Z, tau = setup
    B = make_baseline(Z, tau, det.window, "no_change")
    D = Z.shape[1]
    d0, i0 = deletion_insertion(det, Z, B, tau, np.arange(D), 0)
    dD, iD = deletion_insertion(det, Z, B, tau, np.arange(D), D)
    assert d0 == pytest.approx(0) and i0 == pytest.approx(0)
    assert dD == pytest.approx(1) and iD == pytest.approx(1)


def test_ig_beats_random_ordering(setup):
    _, det, Z, tau = setup
    a = attribute(det, Z, tau)
    B = make_baseline(Z, tau, det.window, "no_change")
    f = evaluate_ranking(det, Z, B, tau, a.ranking, k=3, n_random=30)
    assert f.deletion_advantage > 0 and f.insertion_advantage > 0
    assert 0 < f.deletion_p <= 1 and len(f.deletion_curve) == Z.shape[1]


def test_precision_at_k():
    assert precision_at_k([2, 5, 1, 0], [5, 2, 9]) == pytest.approx(2 / 3)
    assert precision_at_k([0, 1], [1], k=2) == pytest.approx(0.5)


# --------------------------------------------------------------- diagnostics
def test_diagnostics_flag_the_right_property():
    rng = np.random.default_rng(0)
    T, tau, w = 400, 200, 60
    Z = rng.normal(size=(T, 4))
    Z[tau:, 0] += 3.0                          # mean shift
    Z[tau:, 1] *= 3.0                          # variance
    Z[tau:, 2] += 1.5 * np.sin(np.arange(T - tau) * 2.8)  # high frequency
    d = signal_diagnostics(Z, tau, w)
    assert d["mean_shift"].abs().idxmax() == 0
    assert d["persistence"].idxmax() == 0
    assert d["variance_log_ratio"].idxmax() == 1
    assert d.loc[2, "wavelet_energy_log_ratio"] > d.loc[3, "wavelet_energy_log_ratio"] + 0.5
    assert list(d.columns[:1]) == ["channel"]


def test_haar_energy_of_constant_is_zero():
    assert haar_detail_energy(np.ones(64)) == pytest.approx(0)
    assert haar_detail_energy(np.tile([1.0, -1.0], 32)) > 0


# ---------------------------------------------------------- data & pipeline
@pytest.mark.parametrize("change_type", CHANGE_TYPES)
def test_synthetic_case_shapes(change_type):
    c = make_synthetic_case(n_channels=12, length=400, n_affected=2, change_type=change_type, seed=3)
    assert c.X.shape == (400, 12) and len(c.channel_names) == 12
    assert len(c.affected) == 2 and 0 < c.tau < 400
    assert np.isfinite(c.X).all()


def test_synthetic_is_reproducible():
    a, b = make_synthetic_case(seed=7), make_synthetic_case(seed=7)
    assert np.array_equal(a.X, b.X) and a.tau == b.tau


def test_load_csv_and_skab(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 3)), columns=["a", "b", "c"])
    df.insert(0, "time", pd.date_range("2024-01-01", periods=50, freq="s").astype(str))
    df.to_csv(tmp_path / "x.csv", index=False)
    c = load_csv(tmp_path / "x.csv", time_col="time")
    assert c.X.shape == (50, 3) and c.channel_names == ["a", "b", "c"]

    sk = df.rename(columns={"time": "datetime"})
    sk["anomaly"] = 0.0
    sk["changepoint"] = 0.0
    sk.loc[30, "changepoint"] = 1.0
    sk.to_csv(tmp_path / "skab.csv", sep=";", index=False)
    s = load_skab(tmp_path / "skab.csv")
    assert s.tau == 30 and s.X.shape == (50, 3)


def test_explain_change_end_to_end():
    case = make_synthetic_case(seed=0)
    exp = explain_change(case.X, budget=3, n_random=10, channel_names=case.channel_names)
    s = exp.summary()
    json.dumps(s, default=float)
    assert s["boundary"] == exp.tau and len(s["top_channels"]) == 3
    top = exp.top_channels(5)
    assert list(top["rank"]) == [1, 2, 3, 4, 5] and "attribution" in top


def test_explain_change_with_given_boundary():
    case = make_synthetic_case(seed=0)
    exp = explain_change(case.X, tau=case.tau, n_random=5)
    assert exp.tau == case.tau


def test_constant_references_give_identical_ig(setup):
    """The window statistics are shift-invariant, so along any constant
    reference's straight-line path the score is the same and each channel's
    gradient sums to zero over time.  Per-timestep values differ, but the
    channel totals (and therefore the ranking) are identical."""
    _, det, Z, tau = setup
    a = attribute(det, Z, tau, baseline="no_change")
    b = attribute(det, Z, tau, baseline="zeros")
    assert np.allclose(a.channel_scores, b.channel_scores, rtol=1e-6, atol=1e-9)
    assert a.ranking.tolist() == b.ranking.tolist()


def test_make_detector_registry():
    from xcd import DETECTORS, make_detector

    assert set(DETECTORS) == {"window_stat", "contrastive"}
    det = make_detector("window_stat", window=30, aggregation="mean")
    assert det.window == 30 and det.aggregation == "mean"
    with pytest.raises(ValueError):
        make_detector("lstm")


def test_explain_change_reports_detector():
    case = make_synthetic_case(seed=0)
    exp = explain_change(case.X, n_random=5, detector_kwargs={"aggregation": "mean"})
    assert exp.summary()["detector"] == "WindowStatDetector"
    assert exp.detector.aggregation == "mean"
