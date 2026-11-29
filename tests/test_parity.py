"""The DuckDB SQL and the pandas implementation build the same tables."""

from __future__ import annotations

import pandas as pd
import pytest

from pipeline_leaks.duckdb_impl import run_duckdb_pipeline
from pipeline_leaks.medallion import build_gold, build_silver


@pytest.fixture(scope="module")
def both(small_corridor, small_config, scoring):
    features = build_silver(small_corridor, scoring, small_config.tile_deg)
    gold = build_gold(features, small_config.end_date, scoring)
    duck_features, duck_gold = run_duckdb_pipeline(
        small_corridor, small_config.end_date, scoring, small_config.tile_deg
    )
    return features, gold, duck_features, duck_gold


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    return out.sort_values(["date", "cell_id"]).reset_index(drop=True)


def test_silver_features_match(both):
    features, _, duck_features, _ = both
    assert len(features) > 0
    pd.testing.assert_frame_equal(normalise(features), normalise(duck_features), check_dtype=False)


def test_gold_scores_alerts_and_stats_match(both):
    _, gold, _, duck_gold = both
    pd.testing.assert_frame_equal(
        normalise(gold.scores), normalise(duck_gold.scores), check_dtype=False
    )
    pd.testing.assert_frame_equal(
        gold.baselines.reset_index(drop=True), duck_gold.baselines, check_dtype=False
    )
    assert gold.alerts["cell_id"].tolist() == duck_gold.alerts["cell_id"].tolist()
    assert gold.stats == pytest.approx(duck_gold.stats)
