"""Silver and gold layers as SQL in DuckDB, close to the article's Spark SQL.

Differences from the article's SQL, all needed to run without Databricks:

* ``ST_Intersects(point, tile)`` becomes a match on ``floor(lon / tile)`` and
  ``floor(lat / tile)``, which is the same test for axis-aligned grid cells.
* ``CURRENT_DATE`` becomes the ``as_of`` parameter so runs are reproducible.
* ``NULLIF(sigma, 0)`` wraps the article's NULLIF so a zero sigma gives NULL, as Spark's
  non-ANSI division does, instead of an infinite z-score.
* Alert ranking breaks score ties by ``cell_id`` so the order is reproducible.
* Table names drop the catalog prefixes (``bronze_tropomi_ch4`` for ``bronze.tropomi_ch4``).
"""

from __future__ import annotations

import datetime as dt

import duckdb
import pandas as pd

from pipeline_leaks.bronze import Corridor
from pipeline_leaks.config import CLEAR_PIXEL, FEATURE_COLUMNS, SCORE_COLUMNS, ScoringConfig
from pipeline_leaks.medallion import GoldTables

TILE_JOIN = (
    "floor({alias}.longitude / {size}) = tile.ix AND floor({alias}.latitude / {size}) = tile.iy"
)


def register_bronze(con: duckdb.DuckDBPyConnection, corridor: Corridor) -> None:
    """Register the corridor's bronze tables and tiles as DuckDB views.

    Args:
        con: Open DuckDB connection.
        corridor: Simulated bronze tables.
    """
    con.register("row_tiles", corridor.tiles)
    con.register("bronze_tropomi_ch4", corridor.tropomi)
    con.register("bronze_sentinel2_l2a", corridor.sentinel2)
    con.register("bronze_sentinel1_coh", corridor.sentinel1)


def build_silver_sql(
    con: duckdb.DuckDBPyConnection, config: ScoringConfig, tile_deg: float
) -> pd.DataFrame:
    """Create the silver tables (article Step 4) and return multisensor_features.

    Args:
        con: Connection with the bronze views registered.
        config: Scoring settings.
        tile_deg: Tile edge, degrees.

    Returns:
        silver.multisensor_features as a DataFrame.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TABLE silver_tropomi_features AS
        SELECT t.date, tile.cell_id,
               AVG(t.ch4_column_ppb) AS ch4_mean_ppb,
               STDDEV(t.ch4_column_ppb) AS ch4_std_ppb,
               COUNT(*) AS n_obs
        FROM bronze_tropomi_ch4 t
        JOIN row_tiles tile ON {TILE_JOIN.format(alias="t", size=tile_deg)}
        WHERE t.qa_value > {config.qa_min}
        GROUP BY t.date, tile.cell_id
        HAVING COUNT(*) >= {config.min_obs_per_tile}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE silver_optical_features AS
        SELECT s.date, tile.cell_id,
               AVG(s.b04) AS red_mean,
               AVG(s.b08) AS nir_mean,
               AVG((s.b08 - s.b04) / NULLIF(s.b08 + s.b04, 0)) AS ndvi_mean,
               STDDEV((s.b08 - s.b04) / NULLIF(s.b08 + s.b04, 0)) AS ndvi_std
        FROM bronze_sentinel2_l2a s
        JOIN row_tiles tile ON {TILE_JOIN.format(alias="s", size=tile_deg)}
        WHERE s.cloud_mask = {CLEAR_PIXEL}
        GROUP BY s.date, tile.cell_id
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE silver_sar_features AS
        SELECT r.date, tile.cell_id,
               AVG(r.coherence) AS coh_mean,
               STDDEV(r.coherence) AS coh_std
        FROM bronze_sentinel1_coh r
        JOIN row_tiles tile ON {TILE_JOIN.format(alias="r", size=tile_deg)}
        GROUP BY r.date, tile.cell_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE silver_multisensor_features AS
        SELECT COALESCE(a.date, b.date, c.date) AS date,
               COALESCE(a.cell_id, b.cell_id, c.cell_id) AS cell_id,
               a.ch4_mean_ppb, a.ch4_std_ppb,
               b.ndvi_mean, b.ndvi_std,
               c.coh_mean, c.coh_std
        FROM silver_tropomi_features a
        FULL OUTER JOIN silver_optical_features b
            ON a.date = b.date AND a.cell_id = b.cell_id
        FULL OUTER JOIN silver_sar_features c
            ON COALESCE(a.date, b.date) = c.date
            AND COALESCE(a.cell_id, b.cell_id) = c.cell_id
        """
    )
    query = "SELECT * FROM silver_multisensor_features ORDER BY date, cell_id"
    return con.execute(query).df()[FEATURE_COLUMNS]


def build_gold_sql(
    con: duckdb.DuckDBPyConnection, as_of: dt.date, config: ScoringConfig
) -> GoldTables:
    """Create the gold tables (article Steps 5-6) from silver_multisensor_features.

    Args:
        con: Connection holding the silver tables.
        as_of: The day treated as CURRENT_DATE.
        config: Scoring settings.

    Returns:
        Baselines, scores, alerts and statistics.
    """
    today = f"DATE '{as_of.isoformat()}'"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE gold_tile_baselines AS
        SELECT cell_id,
               AVG(ch4_mean_ppb) AS ch4_baseline_ppb,
               STDDEV_POP(ch4_mean_ppb) AS ch4_sigma_ppb,
               AVG(ndvi_mean) AS ndvi_baseline,
               STDDEV_POP(ndvi_mean) AS ndvi_sigma,
               AVG(coh_mean) AS coh_baseline,
               STDDEV_POP(coh_mean) AS coh_sigma,
               COUNT(DISTINCT date) AS n_days
        FROM silver_multisensor_features
        WHERE date >= {today} - INTERVAL {config.baseline_window_days} DAYS
        GROUP BY cell_id
        HAVING COUNT(DISTINCT date) >= {config.min_baseline_days}
        """
    )
    z_ch4 = (
        "(f.ch4_mean_ppb - b.ch4_baseline_ppb) / "
        f"NULLIF(NULLIF(b.ch4_sigma_ppb, {config.ch4_sigma_nullif_ppb}), 0)"
    )
    z_ndvi = (
        "(b.ndvi_baseline - f.ndvi_mean) / "
        f"NULLIF(NULLIF(b.ndvi_sigma, {config.ndvi_sigma_nullif}), 0)"
    )
    z_coh = (
        f"(b.coh_baseline - f.coh_mean) / NULLIF(NULLIF(b.coh_sigma, {config.coh_sigma_nullif}), 0)"
    )
    weights = config.weights
    con.execute(
        f"""
        CREATE OR REPLACE TABLE gold_leak_scores AS
        SELECT f.date, f.cell_id, f.ch4_mean_ppb, f.ndvi_mean, f.coh_mean,
               {z_ch4} AS z_ch4,
               {z_ndvi} AS z_ndvi_decline,
               {z_coh} AS z_coh_loss,
               {weights["z_ch4"]} * COALESCE({z_ch4}, 0)
             + {weights["z_ndvi_decline"]} * COALESCE({z_ndvi}, 0)
             + {weights["z_coh_loss"]} * COALESCE({z_coh}, 0) AS leak_score
        FROM silver_multisensor_features f
        JOIN gold_tile_baselines b USING (cell_id)
        WHERE f.date >= {today} - INTERVAL {config.score_window_days} DAYS
        """
    )
    baselines = con.execute("SELECT * FROM gold_tile_baselines ORDER BY cell_id").df()
    scores = con.execute("SELECT * FROM gold_leak_scores ORDER BY date, cell_id").df()
    stats = (
        con.execute(
            f"""
        SELECT COUNT(*) AS total_tiles, AVG(leak_score) AS mean_score,
               STDDEV(leak_score) AS std_score, MAX(leak_score) AS max_score,
               QUANTILE_CONT(leak_score, {config.stats_quantile}) AS p95_score
        FROM gold_leak_scores WHERE date = {today}
        """
        )
        .df()
        .iloc[0]
    )
    threshold = config.sensor_threshold_sigma
    alerts = con.execute(
        f"""
        SELECT date, cell_id, ch4_mean_ppb, ndvi_mean, coh_mean,
               z_ch4, z_ndvi_decline, z_coh_loss, leak_score,
               ROW_NUMBER() OVER (PARTITION BY date ORDER BY leak_score DESC, cell_id)
                   AS priority_rank
        FROM gold_leak_scores
        WHERE leak_score > {config.alert_threshold_sigma}
          AND (z_ch4 > {threshold} OR z_ndvi_decline > {threshold} OR z_coh_loss > {threshold})
          AND date = {today}
        ORDER BY priority_rank
        """
    ).df()
    return GoldTables(
        baselines=baselines,
        scores=scores[SCORE_COLUMNS],
        alerts=alerts,
        stats={key: float(value) for key, value in stats.items()},
    )


def run_duckdb_pipeline(
    corridor: Corridor, as_of: dt.date, config: ScoringConfig, tile_deg: float
) -> tuple[pd.DataFrame, GoldTables]:
    """Run silver and gold in an in-memory DuckDB database.

    Args:
        corridor: Simulated bronze tables.
        as_of: The day treated as CURRENT_DATE.
        config: Scoring settings.
        tile_deg: Tile edge, degrees.

    Returns:
        silver.multisensor_features and the gold tables.
    """
    with duckdb.connect() as con:
        register_bronze(con, corridor)
        features = build_silver_sql(con, config, tile_deg)
        return features, build_gold_sql(con, as_of, config)
