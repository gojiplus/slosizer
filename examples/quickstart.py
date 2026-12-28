from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile

import slosizer as slz

parser = argparse.ArgumentParser()
parser.add_argument(
    "--refresh-docs", action="store_true", help="Update the four tracked demo figures."
)
args = parser.parse_args()

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

profile = slz.vertex_profile("gemini-2.5-flash-lite")
baseline = slz.make_synthetic_trace(seed=42, scenario="baseline")
optimized = slz.make_synthetic_trace(seed=42, scenario="optimized")
options = slz.PlanOptions(baseline_latency_model=slz.BaselineLatencyModel())

targets = [
    slz.LatencyTarget(slz.LatencySLO(threshold_s=1.5, percentile=0.95)),
    slz.LatencyTarget(slz.LatencySLO(threshold_s=1.5, percentile=0.99)),
    slz.ThroughputTarget(
        percentile=0.99, max_overload_probability=0.01, windows_s=(1.0, 5.0, 30.0)
    ),
]

comparison = slz.compare_scenarios(
    {"baseline": baseline, "optimized": optimized},
    profile,
    targets,
    options=options,
)
comparison.to_parquet(OUTPUT_DIR / "comparison.parquet", index=False)

baseline.frame.to_parquet(
    OUTPUT_DIR / "synthetic_request_trace_baseline.parquet", index=False
)
optimized.frame.to_parquet(
    OUTPUT_DIR / "synthetic_request_trace_optimized.parquet", index=False
)

latency_target = slz.LatencyTarget(slz.LatencySLO(threshold_s=1.5, percentile=0.99))
slz.plot_latency_vs_units(
    baseline,
    profile,
    units=range(1, 13),
    options=options,
    target=latency_target,
    log_scale=True,
    path=OUTPUT_DIR / "latency_vs_capacity.png",
)
slz.plot_required_units_distribution(
    baseline,
    profile,
    path=OUTPUT_DIR / "required_units_distribution.png",
)
slz.plot_capacity_tradeoff(
    comparison,
    path=OUTPUT_DIR / "scenario_benefit.png",
)
slz.plot_slack_tradeoff(
    comparison,
    path=OUTPUT_DIR / "percentile_tradeoff.png",
)

if args.refresh_docs:
    for name in (
        "latency_vs_capacity",
        "required_units_distribution",
        "scenario_benefit",
        "percentile_tradeoff",
    ):
        copyfile(
            OUTPUT_DIR / f"{name}.png",
            OUTPUT_DIR.parents[1] / "docs" / "assets" / f"{name}.png",
        )

print("Wrote synthetic example outputs to", OUTPUT_DIR)
print(comparison.round(3).to_string(index=False))
