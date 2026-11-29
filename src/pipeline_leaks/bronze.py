"""Bronze layer: seeded stand-ins for TROPOMI, Sentinel-2 and Sentinel-1 observations.

Two generators live here:

* :func:`generate_article_tropomi` is the article's ``ingest_tropomi_methane`` synthetic
  generator (Step 3) without Spark or Delta: 100 observations per day around (34 N, 102 W).
* :func:`generate_corridor` builds a pipeline right-of-way, tiles its 500 m buffer into
  250 m cells (Step 2) and simulates all three sensors over those tiles, which the
  silver and gold steps then score. The article reads these inputs from Unity Catalog.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline_leaks.config import (
    CELL_ID,
    CH4,
    CLOUD_MASK,
    COHERENCE,
    DATE,
    DEFAULT_CORRIDOR,
    DEFAULT_TROPOMI,
    LATITUDE,
    LONGITUDE,
    NIR,
    QA_VALUE,
    RED,
    CorridorConfig,
    TropomiConfig,
)

# Points are drawn this far inside their tile (as a fraction of the tile edge) so that
# assigning them back to a cell with floor() never lands on a neighbour through rounding.
TILE_EDGE_MARGIN = 0.01
TROPOMI_SOURCE_LABEL = "SYNTHETIC (not TROPOMI)"  # data_source value in the article


@dataclass(frozen=True)
class Corridor:
    """Simulated bronze tables for one pipeline corridor.

    Attributes:
        tiles: One row per 250 m tile in the ROW buffer (``cell_id``, ``ix``, ``iy``,
            centre longitude/latitude).
        tropomi: TROPOMI methane observations (bronze.tropomi_ch4).
        sentinel2: Sentinel-2 pixels with red/NIR reflectance and cloud mask.
        sentinel1: Sentinel-1 coherence pixels.
        leak_cells: Tiles given a leak signature.
        leak_onset: First day of the simulated leaks.
    """

    tiles: pd.DataFrame
    tropomi: pd.DataFrame
    sentinel2: pd.DataFrame
    sentinel1: pd.DataFrame
    leak_cells: tuple[str, ...]
    leak_onset: dt.date


def generate_article_tropomi(
    start_date: dt.date, end_date: dt.date, config: TropomiConfig = DEFAULT_TROPOMI
) -> pd.DataFrame:
    """Generate the article's synthetic TROPOMI observations and apply its QA filter.

    Draws follow the article's loop order (lat, lon, CH4, leak coin, leak size) from a
    seeded ``RandomState``.

    Args:
        start_date: First day.
        end_date: Last day (inclusive).
        config: Generator settings.

    Returns:
        Observations with the article's schema, filtered to ``qa_value > qa_min``.
    """
    rng = np.random.RandomState(config.seed)
    rows = []
    for date in pd.date_range(start_date, end_date, freq="D"):
        for i in range(config.obs_per_day):
            lat = config.center_lat_deg + rng.randn() * config.spread_deg
            lon = config.center_lon_deg + rng.randn() * config.spread_deg
            ch4 = config.background_ppb + rng.randn() * config.background_sd_ppb
            if rng.rand() < config.leak_probability:
                ch4 += rng.uniform(config.leak_min_ppb, config.leak_max_ppb)
            rows.append(
                {
                    "observation_id": f"TROPO_{date.strftime('%Y%m%d')}_{i}",
                    DATE: date,
                    LATITUDE: lat,
                    LONGITUDE: lon,
                    CH4: ch4,
                    "ch4_precision_ppb": config.precision_ppb,
                    QA_VALUE: config.qa_value,
                    "data_source": TROPOMI_SOURCE_LABEL,
                }
            )
    frame = pd.DataFrame(rows)
    return frame[frame[QA_VALUE] > config.qa_min].reset_index(drop=True)


def measure_distance_to_line(
    lon: np.ndarray, lat: np.ndarray, vertices: tuple[tuple[float, float], ...]
) -> np.ndarray:
    """Return the planar distance in degrees from each point to a polyline.

    This is what ``ST_Distance`` returns for geometries in a degree-based CRS, the
    same units the article's ``ST_Buffer(geom, 0.0045)`` uses.

    Args:
        lon: Point longitudes, degrees.
        lat: Point latitudes, degrees.
        vertices: Polyline vertices as (longitude, latitude), degrees.

    Returns:
        Distance of each point to the nearest segment, degrees.
    """
    points = np.column_stack([lon, lat])
    best = np.full(len(points), np.inf)
    for (x0, y0), (x1, y1) in zip(vertices[:-1], vertices[1:], strict=True):
        start = np.array([x0, y0])
        segment = np.array([x1 - x0, y1 - y0])
        t = np.clip((points - start) @ segment / (segment @ segment), 0.0, 1.0)
        nearest = start + t[:, None] * segment
        best = np.minimum(best, np.linalg.norm(points - nearest, axis=1))
    return best


def build_row_tiles(config: CorridorConfig = DEFAULT_CORRIDOR) -> pd.DataFrame:
    """Tessellate the ROW buffer into square tiles (Step 2, ``ST_MakeGrid`` variant).

    A grid cell belongs to the buffer when its centre lies within ``buffer_deg`` of the
    pipeline.

    Args:
        config: Corridor settings.

    Returns:
        Tiles with ``cell_id`` ("ix_iy"), integer grid indices and centre coordinates.
    """
    lons, lats = zip(*config.vertices_lon_lat, strict=True)
    size = config.tile_deg
    ix = np.arange(
        np.floor((min(lons) - config.buffer_deg) / size),
        np.floor((max(lons) + config.buffer_deg) / size) + 1,
    ).astype(int)
    iy = np.arange(
        np.floor((min(lats) - config.buffer_deg) / size),
        np.floor((max(lats) + config.buffer_deg) / size) + 1,
    ).astype(int)
    grid_x, grid_y = (a.ravel() for a in np.meshgrid(ix, iy))
    center_lon = (grid_x + 0.5) * size
    center_lat = (grid_y + 0.5) * size
    inside = measure_distance_to_line(center_lon, center_lat, config.vertices_lon_lat)
    keep = inside <= config.buffer_deg
    tiles = pd.DataFrame(
        {
            "ix": grid_x[keep],
            "iy": grid_y[keep],
            "center_lon": center_lon[keep],
            "center_lat": center_lat[keep],
        }
    )
    tiles.insert(0, CELL_ID, tiles["ix"].astype(str) + "_" + tiles["iy"].astype(str))
    return tiles.sort_values(["ix", "iy"]).reset_index(drop=True)


def list_acquisition_dates(config: CorridorConfig, revisit_days: int) -> pd.DatetimeIndex:
    """Return the days a sensor images the corridor, counted back from ``end_date``.

    Args:
        config: Corridor settings.
        revisit_days: Revisit interval, days (1 for daily).

    Returns:
        Acquisition dates in ascending order.
    """
    days = pd.date_range(config.start_date, config.end_date, freq="D")
    offsets = (pd.Timestamp(config.end_date) - days).days
    return days[offsets % revisit_days == 0]


def scatter_points_in_tiles(
    rng: np.random.Generator,
    tiles: pd.DataFrame,
    dates: pd.DatetimeIndex,
    per_tile: int,
    tile_deg: float,
) -> pd.DataFrame:
    """Place ``per_tile`` random points inside every tile on every date.

    Args:
        rng: Random generator.
        tiles: Output of :func:`build_row_tiles`.
        dates: Acquisition dates.
        per_tile: Points per tile per date.
        tile_deg: Tile edge, degrees.

    Returns:
        Points with ``date``, longitude, latitude and the generating ``source_cell``.
    """
    n_tiles = len(tiles)
    n = len(dates) * n_tiles * per_tile
    date_col = np.repeat(dates.values, n_tiles * per_tile)
    tile_idx = np.tile(np.repeat(np.arange(n_tiles), per_tile), len(dates))
    offset_x = rng.uniform(TILE_EDGE_MARGIN, 1.0 - TILE_EDGE_MARGIN, n)
    offset_y = rng.uniform(TILE_EDGE_MARGIN, 1.0 - TILE_EDGE_MARGIN, n)
    return pd.DataFrame(
        {
            DATE: date_col,
            LONGITUDE: (tiles["ix"].to_numpy()[tile_idx] + offset_x) * tile_deg,
            LATITUDE: (tiles["iy"].to_numpy()[tile_idx] + offset_y) * tile_deg,
            "source_cell": tiles[CELL_ID].to_numpy()[tile_idx],
        }
    )


def mark_leaking(
    points: pd.DataFrame, leak_cells: tuple[str, ...], leak_onset: dt.date
) -> np.ndarray:
    """Return a mask of points inside a leaking tile on or after the leak onset.

    Args:
        points: Output of :func:`scatter_points_in_tiles`.
        leak_cells: Tiles with a leak.
        leak_onset: First leak day.

    Returns:
        Boolean mask aligned with ``points``.
    """
    in_cell = points["source_cell"].isin(leak_cells).to_numpy()
    return in_cell & (points[DATE] >= pd.Timestamp(leak_onset)).to_numpy()


def generate_corridor(config: CorridorConfig = DEFAULT_CORRIDOR) -> Corridor:
    """Simulate the corridor tiles and all three sensors' bronze observations.

    Args:
        config: Corridor and sensor settings.

    Returns:
        The simulated bronze tables.
    """
    rng = np.random.default_rng(config.seed)
    tiles = build_row_tiles(config)
    leak_cells = tuple(
        sorted(rng.choice(tiles[CELL_ID].to_numpy(), config.n_leak_tiles, replace=False))
    )
    leak_onset = config.end_date - dt.timedelta(days=config.leak_onset_days_before_end)

    daily = list_acquisition_dates(config, 1)
    tropomi = scatter_points_in_tiles(
        rng, tiles, daily, config.tropomi_points_per_tile, config.tile_deg
    )
    ch4 = config.ch4_background_ppb + rng.normal(0.0, config.ch4_sd_ppb, len(tropomi))
    random_leak = rng.random(len(tropomi)) < config.ch4_random_leak_probability
    enhancement = rng.uniform(config.ch4_leak_min_ppb, config.ch4_leak_max_ppb, len(tropomi))
    ch4 += np.where(random_leak | mark_leaking(tropomi, leak_cells, leak_onset), enhancement, 0.0)
    tropomi[CH4] = ch4
    tropomi[QA_VALUE] = config.tropomi_qa_value

    s2_dates = list_acquisition_dates(config, config.s2_revisit_days)
    sentinel2 = scatter_points_in_tiles(
        rng, tiles, s2_dates, config.s2_pixels_per_tile, config.tile_deg
    )
    ndvi = config.ndvi_healthy + rng.normal(0.0, config.ndvi_sd, len(sentinel2))
    drop = rng.uniform(config.ndvi_drop_min, config.ndvi_drop_max, len(sentinel2))
    ndvi -= np.where(mark_leaking(sentinel2, leak_cells, leak_onset), drop, 0.0)
    sentinel2[NIR] = config.nir_reflectance
    sentinel2[RED] = config.nir_reflectance * (1.0 - ndvi) / (1.0 + ndvi)
    sentinel2[CLOUD_MASK] = (rng.random(len(sentinel2)) < config.s2_cloud_probability).astype(int)

    s1_dates = list_acquisition_dates(config, config.s1_revisit_days)
    sentinel1 = scatter_points_in_tiles(
        rng, tiles, s1_dates, config.s1_pixels_per_tile, config.tile_deg
    )
    baseline = rng.uniform(config.coherence_min, config.coherence_max, len(sentinel1))
    leaking = rng.uniform(config.coherence_leak_min, config.coherence_leak_max, len(sentinel1))
    sentinel1[COHERENCE] = np.where(
        mark_leaking(sentinel1, leak_cells, leak_onset), leaking, baseline
    )

    return Corridor(
        tiles=tiles,
        tropomi=tropomi.drop(columns="source_cell"),
        sentinel2=sentinel2.drop(columns="source_cell"),
        sentinel1=sentinel1.drop(columns="source_cell"),
        leak_cells=leak_cells,
        leak_onset=leak_onset,
    )
