"""Shared fixtures: a small simulated corridor that runs in well under a second."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pipeline_leaks.bronze import Corridor, generate_corridor
from pipeline_leaks.config import CorridorConfig, ScoringConfig


@pytest.fixture(scope="session")
def small_config() -> CorridorConfig:
    """A 2-vertex, 20-day corridor (enough days for the 15-day baseline rule)."""
    return replace(
        CorridorConfig(),
        vertices_lon_lat=((-102.0, 34.0), (-101.95, 34.01)),
        n_days=20,
        n_leak_tiles=2,
    )


@pytest.fixture(scope="session")
def small_corridor(small_config: CorridorConfig) -> Corridor:
    return generate_corridor(small_config)


@pytest.fixture(scope="session")
def scoring() -> ScoringConfig:
    return ScoringConfig()
