"""Silver and gold steps on small hand-built tables."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pipeline_leaks.config import ScoringConfig
from pipeline_leaks.medallion import (
    apply_nullif,
    assign_tiles,
    build_tropomi_features,
    compute_baselines,
    score_tiles,
    select_alerts,
    summarize_scores,
)

TILE = 0.0025
TILES = pd.DataFrame({"cell_id": ["0_0", "1_0"], "ix": [0, 1], "iy": [0, 0]})
DAY = pd.Timestamp("2025-10-24")


def test_assign_tiles_drops_points_outside_every_tile():
    points = pd.DataFrame({"longitude": [0.001, 0.003, 0.009], "latitude": [0.001, 0.001, 0.001]})
    joined = assign_tiles(points, TILES, TILE)
    assert joined["cell_id"].tolist() == ["0_0", "1_0"]


def test_tropomi_features_apply_qa_and_minimum_count():
    tropomi = pd.DataFrame(
        {
            "date": [DAY] * 5,
            "longitude": [0.001, 0.001, 0.001, 0.003, 0.003],
            "latitude": [0.001] * 5,
            "ch4_column_ppb": [1850.0, 1860.0, 1870.0, 1900.0, 1900.0],
            "qa_value": [0.85, 0.85, 0.85, 0.85, 0.85],
        }
    )
    features = build_tropomi_features(tropomi, TILES, TILE, ScoringConfig())
    assert features["cell_id"].tolist() == ["0_0"]  # tile 1_0 has 2 < 3 observations
    assert features["ch4_mean_ppb"].iloc[0] == pytest.approx(1860.0)
    assert features["ch4_std_ppb"].iloc[0] == pytest.approx(10.0)  # sample std


def test_nullif_matches_sql():
    sigma = pd.Series([10.0, 12.0, 0.0])
    assert apply_nullif(sigma, 10.0).isna().tolist() == [True, False, True]


def make_features(n_days: int, last_ch4: float) -> pd.DataFrame:
    dates = pd.date_range(end=DAY, periods=n_days, freq="D")
    ch4 = np.where(np.arange(n_days) % 2 == 0, 1840.0, 1860.0)
    ch4[-1] = last_ch4
    return pd.DataFrame(
        {
            "date": dates,
            "cell_id": "0_0",
            "ch4_mean_ppb": ch4,
            "ch4_std_ppb": 5.0,
            "ndvi_mean": np.nan,
            "ndvi_std": np.nan,
            "coh_mean": np.nan,
            "coh_std": np.nan,
        }
    )


def test_baselines_need_fifteen_distinct_days():
    config = ScoringConfig()
    assert compute_baselines(make_features(14, 1850.0), DAY.date(), config).empty
    assert len(compute_baselines(make_features(15, 1850.0), DAY.date(), config)) == 1


def test_scores_weight_the_methane_z_and_ignore_missing_sensors():
    config = ScoringConfig()
    features = make_features(31, 1950.0)
    baselines = compute_baselines(features, DAY.date(), config)
    scores = score_tiles(features, baselines, DAY.date(), config)
    assert len(scores) == 8  # dates >= CURRENT_DATE - 7 days, inclusive
    today = scores.iloc[-1]
    expected_z = (1950.0 - baselines["ch4_baseline_ppb"][0]) / baselines["ch4_sigma_ppb"][0]
    assert today["z_ch4"] == pytest.approx(expected_z)
    assert today["leak_score"] == pytest.approx(0.5 * expected_z)
    assert np.isnan(today["z_ndvi_decline"])


def test_alerts_need_score_and_one_sensor_above_threshold():
    scores = pd.DataFrame(
        {
            "date": [DAY] * 3,
            "cell_id": ["a", "b", "c"],
            "leak_score": [3.5, 4.0, 2.5],
            "z_ch4": [7.0, 1.5, 5.0],
            "z_ndvi_decline": [0.0, 1.9, 0.0],
            "z_coh_loss": [0.0, 1.9, 0.0],
        }
    )
    alerts = select_alerts(scores, DAY.date(), ScoringConfig())
    assert alerts["cell_id"].tolist() == ["a"]  # b has no sensor > 2, c scores <= 3
    looser = replace(ScoringConfig(), alert_threshold_sigma=2.0)
    assert select_alerts(scores, DAY.date(), looser)["cell_id"].tolist() == ["a", "c"]


def test_summary_statistics():
    scores = pd.DataFrame({"date": [DAY] * 4, "leak_score": [0.0, 1.0, 2.0, 3.0]})
    stats = summarize_scores(scores, dt.date(2025, 10, 24), ScoringConfig())
    assert stats["total_tiles"] == 4
    assert stats["mean_score"] == pytest.approx(1.5)
    assert stats["p95_score"] == pytest.approx(2.85)  # linear interpolation, as Spark percentile
