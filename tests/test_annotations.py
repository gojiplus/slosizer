"""Public annotations must be available to runtime inspection."""

from typing import get_type_hints

import slosizer as slz
from slosizer.simulation import bucket_required_units


def test_public_annotations_resolve() -> None:
    for obj in (
        slz.compare_scenarios,
        slz.CapacityProfile,
        slz.plot_latency_vs_units,
        slz.vertex_profile,
        bucket_required_units,
    ):
        assert get_type_hints(obj)
