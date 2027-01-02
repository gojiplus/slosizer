"""Public annotations must be available to runtime inspection."""

from typing import get_type_hints

import slosizer as slz


def test_public_annotations_resolve() -> None:
    for obj in (
        slz.compare_scenarios,
        slz.CapacityProfile,
        slz.plot_latency_vs_units,
        slz.vertex_profile,
    ):
        assert get_type_hints(obj)
