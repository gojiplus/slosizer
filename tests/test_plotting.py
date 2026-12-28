"""Tests for plotting contracts."""

from pathlib import Path

import pandas as pd

from slosizer.plotting import plot_slack_tradeoff


def test_slack_tradeoff_uses_shortest_available_window(tmp_path: Path) -> None:
    comparison = pd.DataFrame(
        {
            "scenario": ["baseline"],
            "target": ["throughput-p99"],
            "avg_spare_fraction_5s": [0.25],
            "avg_spare_fraction_30s": [0.5],
        }
    )
    output = tmp_path / "slack.png"

    plot_slack_tradeoff(comparison, path=output)

    assert output.is_file()


def test_queue_target_plots_queue_delays(monkeypatch):
    import matplotlib.pyplot as plt

    import slosizer as slz

    frame = pd.DataFrame({"ts": [0, 1], "input_tokens": [8070] * 2, "output_tokens": 0})
    trace = slz.from_dataframe(frame, schema=slz.RequestSchema())
    profile = slz.vertex_profile("gemini-2.5-flash-lite")
    captured = []
    monkeypatch.setattr(
        "slosizer.plotting._maybe_save", lambda _: captured.append(plt.gca())
    )
    slz.plot_latency_vs_units(
        trace,
        profile,
        units=(1, 2),
        target=slz.LatencyTarget(slz.LatencySLO(1.5, 0.95, metric="queue_delay")),
        options=slz.PlanOptions(
            baseline_latency_model=slz.BaselineLatencyModel(intercept_s=10)
        ),
    )
    ax = captured[0]
    assert "Queue delay" in ax.get_ylabel()
    assert list(ax.lines[0].get_ydata()) == [0, 0]


def test_exceedance_denominator_is_per_window(monkeypatch):
    import matplotlib.pyplot as plt

    import slosizer as slz

    frame = pd.DataFrame(
        {"ts": [0, 1, 2, 3], "input_tokens": [0, 8070, 8070, 8070], "output_tokens": 0}
    )
    trace = slz.from_dataframe(frame, schema=slz.RequestSchema())
    profile = slz.vertex_profile("gemini-2.5-flash-lite")
    captured = []
    monkeypatch.setattr(
        "slosizer.plotting._maybe_save", lambda _: captured.append(plt.gca())
    )
    slz.plot_required_units_distribution(trace, profile, windows_s=(1, 2))
    lines = captured[0].get_lines()
    # A half-unit purchase is exceeded by 3/4 of one-second buckets
    # and 1/2 of two-second buckets.
    for line, expected in zip(lines, [0.75, 0.5], strict=True):
        points = line.get_path().vertices
        assert points[points[:, 0] <= 0.5][-1, 1] == expected
