"""Internal utility functions for capacity calculations."""

from __future__ import annotations

import math
from bisect import bisect_left
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from slosizer.schema import OutputTokenSource

if TYPE_CHECKING:
    import pandas as pd

    from slosizer.schema import CapacityProfile


def round_up_to_increment(units: float, minimum: int, increment: int) -> int:
    """Round capacity units up to the nearest valid purchase amount.

    Args:
        units: Raw number of units needed.
        minimum: Minimum allowed units.
        increment: Purchase increment constraint.

    Returns:
        Rounded-up unit count satisfying constraints.
    """
    base = max(float(minimum), units)
    return int(math.ceil(base / increment) * increment)


def with_headroom(units: int, factor: float, increment: int) -> int:
    """Add a decimal buffer to a feasible purchase before rounding up once."""
    return math.ceil(units * (1 + Fraction(str(factor))) / increment) * increment


def capacity_candidates(minimum: int, increment: int, maximum: int) -> list[int]:
    """Return legal nonzero capacity choices within a search limit.

    Provider purchase increments form a grid anchored at zero. The first legal
    choice is therefore the smallest multiple of ``increment`` that is at least
    ``minimum``.
    """
    first = round_up_to_increment(minimum, minimum, increment)
    if first > maximum:
        return []
    return list(range(first, maximum + 1, increment))


def empirical_quantile(values: np.ndarray | pd.Series, quantile: float) -> float:
    """Return the inverse empirical CDF at ``quantile`` without interpolation."""
    # Compare the attained share directly. For example, computing
    # ceil(100 * 0.07) would select observation eight instead of seven.
    n = len(values)
    rank = bisect_left(range(1, n + 1), quantile, key=lambda k: k / n)
    return float(np.partition(np.asarray(values), rank)[rank])


def selected_output_tokens(
    frame: pd.DataFrame, source: str | OutputTokenSource
) -> np.ndarray:
    """Select output token values based on source preference.

    Args:
        frame: DataFrame with output_tokens and max_output_tokens columns.
        source: OutputTokenSource.OBSERVED or OutputTokenSource.MAX_OUTPUT_TOKENS.

    Returns:
        Array of output token counts.

    Raises:
        ValueError: If ``source`` is not a supported output-token source.
    """
    try:
        token_source = OutputTokenSource(source)
    except ValueError as error:
        allowed = ", ".join(item.value for item in OutputTokenSource)
        raise ValueError(f"output_token_source must be one of: {allowed}") from error

    if token_source is OutputTokenSource.MAX_OUTPUT_TOKENS:
        return frame["max_output_tokens"].to_numpy()
    return frame["output_tokens"].to_numpy()


def adjusted_work(
    frame: pd.DataFrame,
    profile: CapacityProfile,
    *,
    output_token_source: str | OutputTokenSource = "observed",
) -> np.ndarray:
    """Compute weighted token work for each request.

    Applies provider-specific token weights and long-context adjustments
    to compute the effective work each request contributes to capacity.

    Args:
        frame: DataFrame with token count columns.
        profile: Capacity profile with token weights.
        output_token_source: OutputTokenSource.OBSERVED or OutputTokenSource.MAX_OUTPUT_TOKENS.

    Returns:
        Array of adjusted work values per request.
    """
    work, scale = scaled_work(frame, profile, output_token_source)
    return np.asarray(work / scale, dtype=float)


def scaled_work(
    frame: pd.DataFrame, profile: CapacityProfile, output_token_source: str
) -> tuple[np.ndarray, int]:
    """Express decimal token weights in a common integer unit before summing."""
    inputs = frame["input_tokens"].to_numpy()
    cached = frame["cached_input_tokens"].to_numpy()
    outputs = selected_output_tokens(frame, output_token_source)
    thinking = frame["thinking_tokens"].to_numpy()
    columns = (
        (inputs - cached, profile.input_weight, profile.long_input_input_weight),
        (cached, profile.cached_input_weight, profile.long_input_cached_input_weight),
        (outputs, profile.output_weight, profile.long_input_output_weight),
        (thinking, profile.thinking_weight, profile.long_input_thinking_weight),
    )
    weights = {
        value: Fraction(str(value))
        for _, normal, long in columns
        for value in (normal, long)
        if value is not None
    }
    scale = math.lcm(*(w.denominator for w in weights.values()))
    prices = {value: int(w * scale) for value, w in weights.items()}
    # Python integers also cover profiles whose common denominator or
    # accumulated work exceeds the range of a NumPy int64.
    work = np.zeros(len(frame), dtype=object)
    for counts, normal, long in columns:
        price = prices[normal]
        if profile.long_input_threshold is not None and long is not None:
            price = np.where(inputs > profile.long_input_threshold, prices[long], price)
        work += counts.astype(np.int64).astype(object) * price
    return work, scale
