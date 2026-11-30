"""Tests for the optional PyTorch backend (skipped when torch is missing)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xcd import attribute, make_synthetic_case  # noqa: E402
from xcd.torch_detector import ContrastiveDetector  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    case = make_synthetic_case(n_channels=6, length=300, seed=0)
    det = ContrastiveDetector(window=30, epochs=3, hidden=16, embed_dim=8, seed=0).fit(case.X)
    return case, det, det.standardize(case.X)


def test_training_runs_and_logs_loss(fitted):
    _, det, _ = fitted
    assert len(det.loss_history_) == 3 and np.isfinite(det.loss_history_).all()


def test_score_matches_smoothed_profile(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    assert det.score(Z, tau) == pytest.approx(det.smoothed_profile(Z)[tau], rel=1e-6)


def test_autograd_matches_finite_differences(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    G = det.grad(Z, tau)
    rng = np.random.default_rng(0)
    a, b = det.receptive_span(tau, len(Z))
    for _ in range(10):
        i, j, h = rng.integers(a, b), rng.integers(Z.shape[1]), 1e-6
        Zp, Zm = Z.copy(), Z.copy()
        Zp[i, j] += h
        Zm[i, j] -= h
        fd = (det.score(Zp, tau) - det.score(Zm, tau)) / (2 * h)
        assert fd == pytest.approx(G[i, j], rel=1e-3, abs=1e-7)


def test_ig_completeness_with_torch_backend(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    a = attribute(det, Z, tau, method="ig", baseline="zeros", steps=128)
    assert a.completeness_gap < 0.05


def test_pipeline_and_cli_with_contrastive(tmp_path, capsys):
    import json

    from xcd import explain_change
    from xcd.cli import main

    case = make_synthetic_case(n_channels=6, length=300, seed=1)
    exp = explain_change(case.X, window=30, n_random=5, budget=2, detector_kind="contrastive",
                         detector_kwargs={"epochs": 2, "hidden": 16, "embed_dim": 8})
    assert exp.summary()["detector"] == "ContrastiveDetector"
    assert len(exp.detector.loss_history_) == 2

    assert main(["demo", "--detector", "contrastive", "--epochs", "2", "--window", "40", "--budget", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["detector"] == "ContrastiveDetector"


def test_registry_builds_contrastive():
    from xcd import make_detector, torch_available

    assert torch_available()
    det = make_detector("contrastive", window=30, epochs=1)
    assert type(det).__name__ == "ContrastiveDetector" and det.epochs == 1
