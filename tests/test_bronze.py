"""Bronze generators: the article's TROPOMI generator and the simulated corridor."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from pipeline_leaks.bronze import (
    build_row_tiles,
    generate_article_tropomi,
    measure_distance_to_line,
)
from pipeline_leaks.config import CELL_ID, CH4, DATE


def test_article_generator_makes_100_observations_per_day_and_is_seeded():
    first = generate_article_tropomi(dt.date(2025, 1, 1), dt.date(2025, 1, 3))
    second = generate_article_tropomi(dt.date(2025, 1, 1), dt.date(2025, 1, 3))
    assert len(first) == 300  # 3 days x 100 observations; qa 0.85 passes the > 0.5 filter
    pd.testing.assert_frame_equal(first, second)
    assert first["data_source"].unique().tolist() == ["SYNTHETIC (not TROPOMI)"]
    # Background 1850 +/- 30 ppb with at most +80 ppb enhancements.
    assert 1700 < first[CH4].min() and first[CH4].max() < 2050


def test_distance_to_line_handles_segment_ends():
    vertices = ((0.0, 0.0), (1.0, 0.0))
    distance = measure_distance_to_line(np.array([0.5, 2.0]), np.array([0.3, 0.0]), vertices)
    assert np.allclose(distance, [0.3, 1.0])


def test_tiles_lie_inside_the_buffer(small_config):
    tiles = build_row_tiles(small_config)
    distance = measure_distance_to_line(
        tiles["center_lon"].to_numpy(),
        tiles["center_lat"].to_numpy(),
        small_config.vertices_lon_lat,
    )
    assert len(tiles) > 0
    assert (distance <= small_config.buffer_deg).all()
    assert tiles[CELL_ID].is_unique


def test_corridor_points_fall_inside_their_tiles(small_corridor, small_config):
    size = small_config.tile_deg
    cells = (
        np.floor(small_corridor.tropomi["longitude"] / size).astype(int).astype(str)
        + "_"
        + np.floor(small_corridor.tropomi["latitude"] / size).astype(int).astype(str)
    )
    assert set(cells) == set(small_corridor.tiles[CELL_ID])


def test_sentinel_revisits_include_the_as_of_day(small_corridor, small_config):
    end = pd.Timestamp(small_config.end_date)
    assert end in set(small_corridor.sentinel2[DATE])
    assert end in set(small_corridor.sentinel1[DATE])
    assert small_corridor.sentinel2[DATE].nunique() == 4  # 20 days, 5-day revisit
