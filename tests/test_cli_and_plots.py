import json

import matplotlib

matplotlib.use("Agg")

from xcd import explain_change, make_synthetic_case  # noqa: E402
from xcd import plotting  # noqa: E402
from xcd.cli import main  # noqa: E402


def test_cli_demo_writes_report(tmp_path, capsys):
    assert main(["demo", "--seed", "1", "--budget", "3", "--out", str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "localisation_error" in printed and "precision_at_k_vs_truth" in printed
    for name in ("profile.png", "top_signals.png", "faithfulness.png", "top_channels.csv", "summary.json"):
        assert (tmp_path / name).exists()


def test_cli_explain_csv(tmp_path, capsys):
    case = make_synthetic_case(seed=2, n_channels=6, length=300)
    path = tmp_path / "data.csv"
    import pandas as pd

    pd.DataFrame(case.X, columns=case.channel_names).to_csv(path, index=False)
    assert main(["explain", str(path), "--window", "40", "--method", "occlusion"]) == 0
    assert json.loads(capsys.readouterr().out)["method"] == "occlusion"


def test_plots_render():
    case = make_synthetic_case(seed=0)
    exp = explain_change(case.X, n_random=5)
    for fig in (
        plotting.plot_profile(exp, case.tau),
        plotting.plot_top_signals(exp, true_channels=case.affected),
        plotting.plot_attribution_bars(exp),
        plotting.plot_faithfulness(exp),
    ):
        assert fig.axes
