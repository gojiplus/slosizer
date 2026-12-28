"""Check replay against independently counted work and achieved request shares."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from slosizer import (
    BaselineLatencyModel,
    PlanOptions,
    RequestSchema,
    ThroughputTarget,
    from_dataframe,
    plan_capacity,
    simulate_capacity,
    vertex_profile,
)
from slosizer._utils import empirical_quantile, with_headroom
from slosizer.simulation import (
    bucket_required_units,
    bucket_with_tokens,
    fit_baseline_latency_model,
)


def trace_from_inputs(inputs):
    frame = pd.DataFrame(
        {"ts": range(len(inputs)), "input_tokens": inputs, "output_tokens": 0}
    )
    return from_dataframe(frame, schema=RequestSchema())


@pytest.mark.parametrize("parts", [1, 269, 807])
@pytest.mark.parametrize("change", [-1, 0, 1])
def test_integer_work_across_partitions(parts, change):
    profile = vertex_profile("gemini-2.5-flash-lite")
    counts = [8070 // parts] * parts
    counts[-1] += change
    raw = pd.DataFrame(
        {
            "ts": np.arange(2 * parts) / parts,
            "input_tokens": counts * 2,
            "output_tokens": 0,
        }
    )
    trace = from_dataframe(raw, schema=RequestSchema())
    expected = (8070 + change) / 8070
    throughput = bucket_required_units(
        trace.frame, profile, units=1, windows_s=(1,), output_token_source="observed"
    )
    hybrid = bucket_with_tokens(
        trace.frame, profile, units=1, window_s=1, output_token_source="observed"
    )
    for table in (throughput, hybrid):
        assert table.required_units.tolist() == [expected, expected]
        assert (table.overflow_units > 0).all() == (change > 0)
    plan = plan_capacity(trace, profile, ThroughputTarget(0.99, 0.01, (1,)))
    assert plan.recommended_units == (2 if change > 0 else 1)


def test_fractional_weights_and_long_context_share_bucket_math():
    profile = replace(
        vertex_profile("gemini-2.5-flash-lite"),
        throughput_per_unit=10.1,
        long_input_threshold=1,
        long_input_input_weight=0.5,
    )
    # 11 cached tokens at 0.1, two uncached at 0.5 and two generated at 4.
    raw = pd.DataFrame(
        {
            "ts": [0] * 12,
            "input_tokens": [1] * 11 + [2],
            "cached_input_tokens": [1] * 11 + [0],
            "output_tokens": [1] + [0] * 11,
            "thinking_tokens": [0] * 11 + [1],
        }
    )
    trace = from_dataframe(raw, schema=RequestSchema())
    result = bucket_with_tokens(
        trace.frame, profile, units=1, window_s=1, output_token_source="observed"
    )
    assert result.total_work.tolist() == [10.1]
    assert result.required_units.tolist() == [1]
    assert result.overflow_fraction.tolist() == [0]


def test_fractional_window_edges_and_empty_buckets():
    profile = vertex_profile("gemini-2.5-flash-lite")
    trace = trace_from_inputs([807, 807, 807])
    trace.frame["arrival_s"] = [0, np.nextafter(0.3, 0), 0.3]
    result = bucket_with_tokens(
        trace.frame, profile, units=1, window_s=0.1, output_token_source="observed"
    )
    assert result.bucket_start_s.tolist() == [0, 0.1, 0.2, 0.3]
    assert result.required_units.tolist() == [1, 0, 1, 1]


def test_headroom_applies_to_binding_constraint_and_final_slack():
    profile = vertex_profile("gemini-2.5-flash-lite")
    trace = trace_from_inputs([8070, 8070, 3 * 8070])
    plan = plan_capacity(
        trace,
        profile,
        ThroughputTarget(0.5, 0, (1,)),
        options=PlanOptions(headroom_factor=0.25),
    )
    assert plan.recommended_units == 4
    assert plan.slack_summary.reserved_units.tolist() == [4]
    assert plan.slack_summary.avg_spare_units.item() == pytest.approx(7 / 3)
    assert with_headroom(100, 0.07, 1) == 107
    assert with_headroom(100, 0.07, 5) == 110


def test_percentile_is_share_of_covered_buckets():
    profile = vertex_profile("gemini-2.5-flash-lite")
    trace = trace_from_inputs([8070] * 95 + [8070 * 5] * 5)
    plan = plan_capacity(trace, profile, ThroughputTarget(0.95, None, (1,)))
    assert plan.recommended_units == 1
    assert plan.slack_summary.p95_required_units.item() == 1
    assert plan.slack_summary.overload_probability.item() == 0.05
    for count in range(1, 101):
        assert empirical_quantile(np.arange(1, 101), count / 100) == count


def test_unsorted_trace_is_replayed_chronologically_without_mutation():
    profile = vertex_profile("gemini-2.5-flash-lite")
    trace = trace_from_inputs([8070] * 3)
    reversed_trace = replace(trace, frame=trace.frame.iloc[::-1])
    result = simulate_capacity(
        reversed_trace,
        profile,
        units=1,
        options=PlanOptions(baseline_latency_model=BaselineLatencyModel()),
    )
    assert result.request_level.queue_delay_s.tolist() == [0, 0, 0]
    assert reversed_trace.frame.arrival_s.tolist() == [2, 1, 0]


def test_nonnegative_fit_reoptimizes_intercept():
    # A decreasing series has a best nonnegative slope of zero. Once that
    # constraint binds, the intercept must be the mean rather than 21.
    trace = trace_from_inputs(range(1, 21))
    trace.frame["observed_latency_s"] = 21 - trace.frame.input_tokens
    model = fit_baseline_latency_model(trace)
    assert model.input_token_s == 0
    assert model.intercept_s == pytest.approx(10.5)


def test_cache_and_output_assumptions_reach_latency_model():
    profile = vertex_profile("gemini-2.5-flash-lite")
    trace = trace_from_inputs([10, 10])
    trace.frame["cached_input_tokens"] = [10, 0]
    trace.frame["max_output_tokens"] = [5, 5]
    model = BaselineLatencyModel(0, 1, 0.1, 2, 0)
    options = PlanOptions(
        baseline_latency_model=model, output_token_source="max_output_tokens"
    )
    result = simulate_capacity(trace, profile, units=1, options=options)
    assert result.request_level.baseline_latency_s.tolist() == [11, 20]
    assert result.request_level.output_tokens.tolist() == [0, 0]
