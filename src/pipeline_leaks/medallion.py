"""Silver and gold layers in pandas: the article's Spark SQL, step by step.

Each function names the article table it builds. ``duckdb_impl`` runs the same SQL in
DuckDB, and ``tests/test_parity.py`` checks that both give the same tables.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline_leaks.bronze import Corridor
from pipeline_leaks.config import (
    CELL_ID,
    CH4,
    CLEAR_PIXEL,
    CLOUD_MASK,
    COHERENCE,
    DATE,
    FEATURE_COLUMNS,
    LATITUDE,
    LONGITUDE,
    NIR,
    QA_VALUE,
    RED,
    SCORE_COLUMNS,
    Z_COLUMNS,
    ScoringConfig,
)

KEYS = [DATE, CELL_ID]


@dataclass(frozen=True)
class GoldTables:
    """Outputs of the gold layer.

    Attributes:
        baselines: gold.tile_baselines, one row per tile with enough history.
        scores: gold.leak_scores for the scoring window.
        alerts: Today's alerts with ``priority_rank`` (generate_daily_alerts).
        stats: Leak-score statistics for today (visualize_leak_scores).
    """

    baselines: pd.DataFrame
    scores: pd.DataFrame
    alerts: pd.DataFrame
    stats: dict[str, float]


def assign_tiles(observations: pd.DataFrame, tiles: pd.DataFrame, tile_deg: float) -> pd.DataFrame:
    """Spatially join observations to the tiles that contain them (ST_Intersects).

    Tiles are axis-aligned grid cells, so containment reduces to matching
    ``floor(lon / tile_deg)`` and ``floor(lat / tile_deg)``. Observations outside every
    tile are dropped, as the article's inner join drops them.

    Args:
        observations: Bronze rows with longitude and latitude, degrees.
        tiles: Tiles from :func:`pipeline_leaks.bronze.build_row_tiles`.
        tile_deg: Tile edge, degrees.

    Returns:
        ``observations`` with a ``cell_id`` column, restricted to rows inside a tile.
    """
    located = observations.assign(
        ix=np.floor(observations[LONGITUDE] / tile_deg).astype(int),
        iy=np.floor(observations[LATITUDE] / tile_deg).astype(int),
    )
    return located.merge(tiles[[CELL_ID, "ix", "iy"]], on=["ix", "iy"], how="inner")


def build_tropomi_features(
    tropomi: pd.DataFrame, tiles: pd.DataFrame, tile_deg: float, config: ScoringConfig
) -> pd.DataFrame:
    """Build silver.tropomi_features: per tile-day methane mean, std and count.

    Args:
        tropomi: bronze.tropomi_ch4 rows.
        tiles: ROW tiles.
        tile_deg: Tile edge, degrees.
        config: Scoring settings (QA cut-off and minimum observations per tile-day).

    Returns:
        Columns date, cell_id, ch4_mean_ppb, ch4_std_ppb, n_obs.
    """
    joined = assign_tiles(tropomi[tropomi[QA_VALUE] > config.qa_min], tiles, tile_deg)
    grouped = joined.groupby(KEYS)[CH4].agg(ch4_mean_ppb="mean", ch4_std_ppb="std", n_obs="size")
    grouped = grouped.reset_index()
    return grouped[grouped["n_obs"] >= config.min_obs_per_tile].reset_index(drop=True)


def build_optical_features(
    sentinel2: pd.DataFrame, tiles: pd.DataFrame, tile_deg: float
) -> pd.DataFrame:
    """Build silver.optical_features: per tile-day red, NIR and NDVI statistics.

    Args:
        sentinel2: Sentinel-2 pixels with b04, b08 and cloud_mask.
        tiles: ROW tiles.
        tile_deg: Tile edge, degrees.

    Returns:
        Columns date, cell_id, red_mean, nir_mean, ndvi_mean, ndvi_std.
    """
    clear = sentinel2[sentinel2[CLOUD_MASK] == CLEAR_PIXEL]
    joined = assign_tiles(clear, tiles, tile_deg)
    total = (joined[NIR] + joined[RED]).replace(0.0, np.nan)  # NULLIF(b08 + b04, 0)
    joined = joined.assign(ndvi=(joined[NIR] - joined[RED]) / total)
    grouped = joined.groupby(KEYS).agg(
        red_mean=(RED, "mean"),
        nir_mean=(NIR, "mean"),
        ndvi_mean=("ndvi", "mean"),
        ndvi_std=("ndvi", "std"),
    )
    return grouped.reset_index()


def build_sar_features(
    sentinel1: pd.DataFrame, tiles: pd.DataFrame, tile_deg: float
) -> pd.DataFrame:
    """Build silver.sar_features: per tile-day coherence mean and std.

    Args:
        sentinel1: Sentinel-1 coherence pixels.
        tiles: ROW tiles.
        tile_deg: Tile edge, degrees.

    Returns:
        Columns date, cell_id, coh_mean, coh_std.
    """
    joined = assign_tiles(sentinel1, tiles, tile_deg)
    grouped = joined.groupby(KEYS)[COHERENCE].agg(coh_mean="mean", coh_std="std")
    return grouped.reset_index()


def merge_features(tropomi: pd.DataFrame, optical: pd.DataFrame, sar: pd.DataFrame) -> pd.DataFrame:
    """Build silver.multisensor_features with full outer joins on (date, cell_id).

    Args:
        tropomi: silver.tropomi_features.
        optical: silver.optical_features.
        sar: silver.sar_features.

    Returns:
        One row per tile-day seen by any sensor, columns in the article's order.
    """
    merged = tropomi.merge(optical, on=KEYS, how="outer").merge(sar, on=KEYS, how="outer")
    return merged[FEATURE_COLUMNS].sort_values(KEYS).reset_index(drop=True)


def build_silver(corridor: Corridor, config: ScoringConfig, tile_deg: float) -> pd.DataFrame:
    """Run every silver step on a simulated corridor.

    Args:
        corridor: :class:`pipeline_leaks.bronze.Corridor`.
        config: Scoring settings.
        tile_deg: Tile edge, degrees.

    Returns:
        silver.multisensor_features.
    """
    return merge_features(
        build_tropomi_features(corridor.tropomi, corridor.tiles, tile_deg, config),
        build_optical_features(corridor.sentinel2, corridor.tiles, tile_deg),
        build_sar_features(corridor.sentinel1, corridor.tiles, tile_deg),
    )


def compute_baselines(
    features: pd.DataFrame, as_of: dt.date, config: ScoringConfig
) -> pd.DataFrame:
    """Build gold.tile_baselines: per-tile mean and population std over the window.

    Args:
        features: silver.multisensor_features.
        as_of: The day treated as CURRENT_DATE.
        config: Scoring settings.

    Returns:
        Baseline means, sigmas and n_days for tiles with enough distinct dates.
    """
    start = pd.Timestamp(as_of - dt.timedelta(days=config.baseline_window_days))
    window = features[features[DATE] >= start]
    grouped = window.groupby(CELL_ID).agg(
        ch4_baseline_ppb=("ch4_mean_ppb", "mean"),
        ch4_sigma_ppb=("ch4_mean_ppb", lambda s: s.std(ddof=0)),
        ndvi_baseline=("ndvi_mean", "mean"),
        ndvi_sigma=("ndvi_mean", lambda s: s.std(ddof=0)),
        coh_baseline=("coh_mean", "mean"),
        coh_sigma=("coh_mean", lambda s: s.std(ddof=0)),
        n_days=(DATE, "nunique"),
    )
    grouped = grouped.reset_index()
    return grouped[grouped["n_days"] >= config.min_baseline_days].reset_index(drop=True)


def apply_nullif(sigma: pd.Series, value: float) -> pd.Series:
    """Return SQL ``NULLIF(sigma, value)``: NaN where ``sigma`` equals ``value``.

    A zero sigma also becomes NaN, matching SQL engines that return NULL for x / 0.

    Args:
        sigma: Baseline standard deviations.
        value: The NULLIF comparison value from the article.

    Returns:
        ``sigma`` with matching (and zero) entries set to NaN.
    """
    return sigma.mask((sigma == value) | (sigma == 0.0))


def score_tiles(
    features: pd.DataFrame, baselines: pd.DataFrame, as_of: dt.date, config: ScoringConfig
) -> pd.DataFrame:
    """Build gold.leak_scores: per-sensor z-scores and the weighted composite score.

    NDVI and coherence z-scores are inverted so that a decline is a positive anomaly.
    Missing z-scores count as 0 in the composite (COALESCE(..., 0)).

    Args:
        features: silver.multisensor_features.
        baselines: gold.tile_baselines.
        as_of: The day treated as CURRENT_DATE.
        config: Scoring settings.

    Returns:
        Scores for dates in the scoring window, columns in the article's order.
    """
    start = pd.Timestamp(as_of - dt.timedelta(days=config.score_window_days))
    recent = features[features[DATE] >= start].merge(baselines, on=CELL_ID, how="inner")
    recent = recent.assign(
        z_ch4=(recent["ch4_mean_ppb"] - recent["ch4_baseline_ppb"])
        / apply_nullif(recent["ch4_sigma_ppb"], config.ch4_sigma_nullif_ppb),
        z_ndvi_decline=(recent["ndvi_baseline"] - recent["ndvi_mean"])
        / apply_nullif(recent["ndvi_sigma"], config.ndvi_sigma_nullif),
        z_coh_loss=(recent["coh_baseline"] - recent["coh_mean"])
        / apply_nullif(recent["coh_sigma"], config.coh_sigma_nullif),
    )
    recent["leak_score"] = sum(
        config.weights[name] * recent[name].fillna(0.0) for name in Z_COLUMNS
    )
    return recent[SCORE_COLUMNS].sort_values(KEYS).reset_index(drop=True)


def select_alerts(scores: pd.DataFrame, as_of: dt.date, config: ScoringConfig) -> pd.DataFrame:
    """Return today's alerts ranked by leak score (generate_daily_alerts).

    Args:
        scores: gold.leak_scores.
        as_of: The day treated as CURRENT_DATE.
        config: Alert thresholds.

    Returns:
        Alerts with ``priority_rank`` (1 = highest score), sorted by rank.
    """
    today = scores[scores[DATE] == pd.Timestamp(as_of)]
    any_sensor = (today[Z_COLUMNS] > config.sensor_threshold_sigma).any(axis=1)
    alerts = today[(today["leak_score"] > config.alert_threshold_sigma) & any_sensor]
    alerts = alerts.sort_values(["leak_score", CELL_ID], ascending=[False, True])
    alerts = alerts.assign(priority_rank=np.arange(1, len(alerts) + 1))
    return alerts.reset_index(drop=True)


def summarize_scores(
    scores: pd.DataFrame, as_of: dt.date, config: ScoringConfig
) -> dict[str, float]:
    """Return the article's leak-score statistics for one day.

    Args:
        scores: gold.leak_scores.
        as_of: The day treated as CURRENT_DATE.
        config: Settings (quantile).

    Returns:
        total_tiles, mean_score, std_score (sample), max_score and p95_score.
    """
    today = scores.loc[scores[DATE] == pd.Timestamp(as_of), "leak_score"]
    return {
        "total_tiles": float(len(today)),
        "mean_score": float(today.mean()),
        "std_score": float(today.std()),
        "max_score": float(today.max()),
        "p95_score": float(today.quantile(config.stats_quantile)),
    }


def build_gold(features: pd.DataFrame, as_of: dt.date, config: ScoringConfig) -> GoldTables:
    """Run every gold step.

    Args:
        features: silver.multisensor_features.
        as_of: The day treated as CURRENT_DATE.
        config: Scoring settings.

    Returns:
        Baselines, scores, alerts and statistics.
    """
    baselines = compute_baselines(features, as_of, config)
    scores = score_tiles(features, baselines, as_of, config)
    return GoldTables(
        baselines=baselines,
        scores=scores,
        alerts=select_alerts(scores, as_of, config),
        stats=summarize_scores(scores, as_of, config),
    )
