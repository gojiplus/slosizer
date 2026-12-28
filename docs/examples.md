
# Synthetic example walkthrough

Run the demo:

```bash
uv run python examples/quickstart.py
```

It generates these files:

- `examples/output/comparison.parquet`
- `examples/output/latency_vs_capacity.png`
- `examples/output/required_units_distribution.png`
- `examples/output/scenario_benefit.png`
- `examples/output/percentile_tradeoff.png`

## What the fake workload is doing

The synthetic trace contains three request classes:

- chat
- rag
- reasoning

The optimized scenario applies four changes:

- prompt compression
- more caching
- tighter generation caps
- reduced thinking-token budgets

## Current synthetic results

`examples/output/comparison.parquet` is generated directly by the demo and is
the authoritative result table. The command also prints that table for quick
inspection, so no second set of numbers is maintained in the documentation.

To refresh the published plots from this run, use `uv run python examples/quickstart.py --refresh-docs`.

## Rendered plots

### Latency vs capacity

Both percentiles use the synthetic baseline trace. The log scale keeps the 1.5-second target visible.

![Latency vs capacity](assets/latency_vs_capacity.png)

### Distribution of required units

Each curve gives the fraction of baseline windows exceeding the capacity on the horizontal axis. The denominator changes with window length.

![Required units distribution](assets/required_units_distribution.png)

### Optimization benefit

![Scenario benefit](assets/scenario_benefit.png)

### Percentile vs slack trade-off

![Slack trade-off](assets/percentile_tradeoff.png)

The optimized scenario changes prompts, cache use and generation lengths together. The comparison cannot isolate any one of these changes or predict savings for a new workload.
