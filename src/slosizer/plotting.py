"""Visualization functions for capacity planning results."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import pandas as pd

from slosizer.schema import (
    CapacityProfile,
    LatencyMetric,
    LatencyTarget,
    PlanOptions,
    RequestTrace,
)
from slosizer.simulation import (
    bucket_required_units,
    fit_baseline_latency_model,
    simulate_capacity,
)


def _maybe_save(path: str | Path | None) -> None:
    """Save figure to path if provided."""
    if path is not None:
        import matplotlib.pyplot as plt

        plt.savefig(path, dpi=180, bbox_inches="tight")


def plot_latency_vs_units(
    trace: RequestTrace,
    profile: CapacityProfile,
    *,
    units: Iterable[int],
    options: PlanOptions | None = None,
    target: LatencyTarget | None = None,
    log_scale: bool = False,
    path: str | Path | None = None,
) -> None:
    """Plot latency percentiles as a function of reserved capacity.

    Args:
        trace: Request trace to simulate.
        profile: Capacity profile.
        units: Capacity unit values to plot.
        options: Planning options.
        target: Optional latency target to show as horizontal line.
        log_scale: Use a log axis for strictly positive latency percentiles.
        path: Optional path to save the figure.
    """
    import matplotlib.pyplot as plt

    if options is None:
        options = PlanOptions()
    if options.baseline_latency_model is None:
        options = replace(
            options, baseline_latency_model=fit_baseline_latency_model(trace)
        )

    from matplotlib.ticker import LogLocator, MaxNLocator, StrMethodFormatter

    is_queue = target is not None and target.slo.metric == LatencyMetric.QUEUE_DELAY
    metric = "queue_delay" if is_queue else "latency"
    name = "queue delay" if is_queue else "latency"
    capacities = sorted(set(units))
    values = []
    for unit in capacities:
        simulation = simulate_capacity(trace, profile, units=int(unit), options=options)
        values.append(simulation.latency_summary.iloc[0])
    figure, ax = plt.subplots(figsize=(8.5, 4.6))
    for percentile, marker, color in [(95, "o", "#226082"), (99, "s", "#ae4917")]:
        series = [row[f"p{percentile}_{metric}_s"] for row in values]
        ax.plot(
            capacities,
            series,
            marker=marker,
            color=color,
            label=f"p{percentile} {name}",
        )
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    if target is not None:
        threshold = target.slo.threshold_s
        ax.axhline(
            threshold,
            color="#414141",
            linestyle="--",
            label=f"Target ({threshold:g} s)",
        )
    if len(capacities) <= 12:
        ax.set_xticks(capacities)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    ax.set_xlabel(f"Provisioned {profile.unit_name}s")
    ax.set_ylabel(
        f"{name.capitalize()} (seconds" + (", log scale)" if log_scale else ")")
    )
    ax.set_title(f"{name.capitalize()} vs provisioned capacity", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    _maybe_save(path)
    plt.close()


def plot_required_units_distribution(
    trace: RequestTrace,
    profile: CapacityProfile,
    *,
    windows_s: tuple[float, ...] = (1.0, 5.0, 30.0),
    options: PlanOptions | None = None,
    path: str | Path | None = None,
) -> None:
    """Plot the share of buckets exceeding each capacity for each window size.

    Args:
        trace: Request trace to analyze.
        profile: Capacity profile.
        windows_s: Time window sizes to plot.
        options: Planning options.
        path: Optional path to save the figure.
    """
    import matplotlib.pyplot as plt

    if options is None:
        options = PlanOptions()

    required = bucket_required_units(
        trace.frame,
        profile,
        units=0,
        windows_s=windows_s,
        output_token_source=options.output_token_source,
    )
    from matplotlib.ticker import PercentFormatter

    _, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, window_s in enumerate(windows_s):
        subset = required[required["window_s"] == float(window_s)]
        ax.ecdf(
            subset["required_units"],
            complementary=True,
            linestyle=("-", "--", ":")[i % 3],
            color=("#226082", "#ae4917", "#3c713e")[i % 3],
            linewidth=2,
            label=f"{window_s:g} s window ({len(subset):,} buckets)",
        )
    ax.set_xlabel(f"Provisioned {profile.unit_name}s")
    ax.set_ylabel("Share of buckets over capacity")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_title("Demand above each capacity level", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    _maybe_save(path)
    plt.close()


def _compare(comparison: pd.DataFrame, column: str, xlabel: str, title: str) -> None:
    """Keep scenarios adjacent and targets in the same order in both panels."""
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    data = comparison.pivot(index="target", columns="scenario", values=column)
    data = data.reindex(comparison["target"].unique())
    data.index = (
        data.index.str.replace("-overload", "\noverload")
        .str.replace("-p", " p")
        .str.replace("<=", " ≤ ")
        .str.replace(r"([0-9])s$", r"\1 s", regex=True)
    )
    ax = data.plot.barh(
        figsize=(8.5, 4),
        width=0.72,
        color=["#226082", "#ae4917"] if data.shape[1] == 2 else None,
    )
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_ylabel("")
    ax.set_xlabel(xlabel)
    if column == "recommended_units":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)


def plot_capacity_tradeoff(
    comparison: pd.DataFrame, *, path: str | Path | None = None
) -> None:
    """Plot recommended capacity across scenarios and targets.

    Args:
        comparison: Output from compare_scenarios.
        path: Optional path to save the figure.
    """
    import matplotlib.pyplot as plt

    _compare(
        comparison,
        "recommended_units",
        "Recommended units",
        "Recommended capacity by scenario",
    )
    _maybe_save(path)
    plt.close()


def plot_slack_tradeoff(
    comparison: pd.DataFrame, *, path: str | Path | None = None
) -> None:
    """Plot spare capacity fraction across scenarios and targets.

    Args:
        comparison: Output from compare_scenarios.
        path: Optional path to save the figure.

    Raises:
        ValueError: If comparison has no average spare-fraction column.
    """
    import matplotlib.pyplot as plt

    prefix = "avg_spare_fraction_"
    spare_fraction_columns = [
        str(column)
        for column in comparison.columns
        if str(column).startswith(prefix) and str(column).endswith("s")
    ]
    if not spare_fraction_columns:
        raise ValueError("comparison DataFrame has no average spare-fraction column")
    spare_fraction_column = min(
        spare_fraction_columns,
        key=lambda column: float(column.removeprefix(prefix).removesuffix("s")),
    )
    window_label = spare_fraction_column.removeprefix(prefix).removesuffix("s")
    _compare(
        comparison,
        spare_fraction_column,
        f"Average spare capacity ({window_label} s window)",
        "Spare capacity by scenario",
    )
    _maybe_save(path)
    plt.close()
