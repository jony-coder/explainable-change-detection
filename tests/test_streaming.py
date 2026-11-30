import io
import json

import numpy as np
import pytest

from xcd import WindowStatDetector
from xcd.data import make_synthetic_stream
from xcd.streaming import StreamEvent, StreamingExplainer, match_events


@pytest.fixture(scope="module")
def run():
    case = make_synthetic_stream(seed=1, strength=1.5)
    se = StreamingExplainer(channel_names=case.channel_names, n_random=10)
    events = list(se.process(case.X))
    return case, se, events


def test_stream_generator():
    c = make_synthetic_stream(seed=3, n_changes=4)
    assert c.X.shape == (3000, 20) and np.isfinite(c.X).all()
    taus = c.meta["taus"]
    assert len(taus) == 4 and taus == sorted(taus) and taus[0] > c.meta["warmup"]
    assert all(len(a) == 3 for a in c.meta["affected"])
    assert np.array_equal(c.X, make_synthetic_stream(seed=3, n_changes=4).X)
    with pytest.raises(ValueError):
        make_synthetic_stream(length=1000, n_changes=5)


def test_catches_clear_changes_with_few_false_alarms(run):
    case, se, events = run
    m = match_events(events, case.meta["taus"], tol=50)
    assert len(m["hits"]) >= 3
    assert len(m["false_alarms"]) <= 1
    for ev, _ in m["hits"]:
        assert ev.latency >= se.lag  # cannot alarm before a full window has arrived


def test_no_alarms_without_changes():
    case = make_synthetic_stream(seed=5, strength=0.0)
    se = StreamingExplainer(explain=False)
    assert len(list(se.process(case.X))) <= 1


def test_streaming_score_matches_offline_profile():
    case = make_synthetic_stream(seed=2)
    X = case.X[:900]
    se = StreamingExplainer(explain=False, recalibrate=0)
    for row in X:
        se.update(row)
    det = WindowStatDetector(sigma_pooling=0.5).fit(X[: se.warmup])
    offline = det.smoothed_profile(det.standardize(X))
    k, v = se.scores()
    assert len(k) > 100
    assert np.allclose(v, offline[k], rtol=1e-9)


def test_memory_is_bounded(run):
    _, se, _ = run
    assert len(se._raw) <= se._keep
    assert len(se._scores) <= 4 * se._keep + 1


def test_events_are_explained_at_the_right_place(run):
    _, _, events = run
    assert events
    for ev in events:
        e = ev.explanation
        assert e.tau + ev.offset == ev.tau
        assert len(ev.top_channels()) == 3
        assert ev.as_dict()["latency"] == ev.detected_at - ev.tau
        assert e.attribution.completeness_gap < 1e-2


def test_status_and_threshold_lifecycle():
    case = make_synthetic_stream(seed=0)
    se = StreamingExplainer(explain=False)
    assert se.status == "warming up" and se.threshold is None
    for row in case.X[: se.warmup]:
        assert se.update(row) is None
    assert se.status == "monitoring" and se.threshold > se.calibration["median"]


def test_adapt_only_widens_noise_scale():
    case = make_synthetic_stream(seed=4)
    det = WindowStatDetector(sigma_pooling=0.5).fit(case.X[:600])
    before = det.sigma_.copy()
    det.adapt(case.X[2000:2400])
    assert np.all(det.sigma_ >= before - 1e-12)


def test_match_events():
    evs = [StreamEvent(tau=t, detected_at=t + 60, score=1.0, threshold=0.5) for t in (98, 500, 1210)]
    m = match_events(evs, [100, 1200, 1800], tol=20)
    assert [j for _, j in m["hits"]] == [0, 1]
    assert m["misses"] == [2] and [e.tau for e in m["false_alarms"]] == [500]


def test_invalid_warmup():
    with pytest.raises(ValueError):
        StreamingExplainer(window=50, warmup=100)


def test_cli_stream_synthetic_and_stdin(capsys, monkeypatch):
    from xcd.cli import main

    assert main(["stream", "--seed", "1"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.strip().splitlines()]
    assert lines[0]["status"] == "warming up" and lines[-1]["status"] == "finished"
    assert lines[-1]["caught"] >= 3 and any("alarm" in x for x in lines)

    case = make_synthetic_stream(seed=2)
    text = ",".join(case.channel_names) + "\n" + "\n".join(",".join(f"{v:.5f}" for v in r) for r in case.X[:1300])
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    assert main(["stream", "-"]) == 0
    out = [json.loads(x) for x in capsys.readouterr().out.strip().splitlines()]
    assert out[-1]["samples"] == 1300 and out[-1]["alarms"] >= 1
