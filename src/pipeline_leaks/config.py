"""Settings for the leak-detection pipeline, the simulated corridor and the article figures.

Run settings an analyst might change live in frozen dataclasses (one docstring line per
field, with units). Fixed facts such as column names and file names are module constants.
The defaults are the values printed in the article.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"
FIGURE_DIR = REPO_ROOT / "figures"
METHANE_FIGURE_NAME = "methane_detection.png"
FUSION_FIGURE_NAME = "multi_sensor_fusion.png"
STYLE_PATH = Path(__file__).with_name("article.mplstyle")

SIMULATED_BANNER = (
    "SIMULATED data: seeded generators stand in for TROPOMI, Sentinel-2 and Sentinel-1 "
    "(no satellite files are read)."
)
SIMULATION_NOTE = (
    "Sensor ranges come from the article's text; nothing is calibrated to the article's "
    "example output, so its alert numbers are not expected to reappear."
)

# Column names shared by the pandas and DuckDB implementations.
DATE = "date"
CELL_ID = "cell_id"
LATITUDE = "latitude"
LONGITUDE = "longitude"
CH4 = "ch4_column_ppb"
QA_VALUE = "qa_value"
RED = "b04"
NIR = "b08"
CLOUD_MASK = "cloud_mask"
COHERENCE = "coherence"
CLEAR_PIXEL = 0  # Sentinel-2 cloud_mask value for a clear pixel (article: cloud_mask = 0)

# Output columns of silver.multisensor_features and gold.leak_scores (article Steps 4-5).
FEATURE_COLUMNS = [
    DATE,
    CELL_ID,
    "ch4_mean_ppb",
    "ch4_std_ppb",
    "ndvi_mean",
    "ndvi_std",
    "coh_mean",
    "coh_std",
]
SCORE_COLUMNS = [
    DATE,
    CELL_ID,
    "ch4_mean_ppb",
    "ndvi_mean",
    "coh_mean",
    "z_ch4",
    "z_ndvi_decline",
    "z_coh_loss",
    "leak_score",
]
Z_COLUMNS = ["z_ch4", "z_ndvi_decline", "z_coh_loss"]


@dataclass(frozen=True)
class TropomiConfig:
    """Synthetic TROPOMI generator from the article's ``ingest_tropomi_methane`` (Step 3)."""

    seed: int = 42
    """Random seed (the article draws from NumPy's global state without a seed)."""
    obs_per_day: int = 100
    """Observations generated per day."""
    center_lat_deg: float = 34.0
    """Latitude of the observation cloud centre, degrees north."""
    center_lon_deg: float = -102.0
    """Longitude of the observation cloud centre, degrees east."""
    spread_deg: float = 0.5
    """Standard deviation of observation positions, degrees."""
    background_ppb: float = 1850.0
    """Background column-averaged methane, ppb."""
    background_sd_ppb: float = 30.0
    """Standard deviation of background methane, ppb."""
    leak_probability: float = 0.05
    """Share of observations that receive a leak enhancement."""
    leak_min_ppb: float = 20.0
    """Smallest leak enhancement, ppb."""
    leak_max_ppb: float = 80.0
    """Largest leak enhancement, ppb."""
    precision_ppb: float = 15.0
    """Reported retrieval precision, ppb."""
    qa_value: float = 0.85
    """Quality flag written on every observation."""
    qa_min: float = 0.5
    """Observations with ``qa_value`` above this are kept (article: > 0.5)."""


@dataclass(frozen=True)
class CorridorConfig:
    """Simulated pipeline right-of-way, tiles and multi-sensor observations (Steps 2-4).

    The article reads the corridor and Sentinel-1/-2 data from Unity Catalog tables and
    leaves the Sentinel ingest functions unimplemented, so this generator supplies them.
    Sensor ranges come from the article's "Satellite Leak Signatures" section; the healthy
    NDVI level and the leak count and onset are this repo's assumptions.
    """

    seed: int = 7
    """Random seed for the corridor generator."""
    vertices_lon_lat: tuple[tuple[float, float], ...] = (
        (-102.25, 33.95),
        (-102.0, 34.0),
        (-101.75, 34.08),
    )
    """Pipeline LineString vertices as (longitude, latitude), degrees."""
    buffer_deg: float = 0.0045
    """ROW buffer half-width, degrees (article: ~500 m at mid-latitudes)."""
    tile_deg: float = 0.0025
    """Square tile edge, degrees (article: 250 m cells)."""
    end_date: dt.date = dt.date(2025, 10, 24)
    """Last simulated day; plays the role of CURRENT_DATE in the article's SQL."""
    n_days: int = 45
    """Number of simulated days ending at ``end_date``."""
    tropomi_points_per_tile: int = 4
    """TROPOMI observations falling in each tile per day."""
    tropomi_qa_value: float = 0.85
    """Quality flag on simulated TROPOMI observations (article generator value)."""
    s2_pixels_per_tile: int = 25
    """Sentinel-2 pixels sampled per tile per acquisition."""
    s2_revisit_days: int = 5
    """Sentinel-2 revisit interval, days (article: 5-day revisit)."""
    s2_cloud_probability: float = 0.2
    """Share of Sentinel-2 pixels flagged as cloud."""
    s1_pixels_per_tile: int = 25
    """Sentinel-1 coherence pixels sampled per tile per pair."""
    s1_revisit_days: int = 6
    """Sentinel-1 pair interval, days (article: 6-12 day pairs)."""
    ch4_background_ppb: float = 1850.0
    """Background methane, ppb (article)."""
    ch4_sd_ppb: float = 30.0
    """Methane scatter, ppb (article)."""
    ch4_random_leak_probability: float = 0.05
    """Share of observations with a random enhancement (article's generator)."""
    ch4_leak_min_ppb: float = 20.0
    """Smallest methane enhancement over a leak, ppb (article)."""
    ch4_leak_max_ppb: float = 80.0
    """Largest methane enhancement over a leak, ppb (article)."""
    ndvi_healthy: float = 0.70
    """Healthy-vegetation NDVI (assumption; not stated in the article)."""
    ndvi_sd: float = 0.05
    """Per-pixel NDVI scatter (assumption)."""
    ndvi_drop_min: float = 0.1
    """Smallest NDVI decline over a leak (article: 0.1-0.3)."""
    ndvi_drop_max: float = 0.3
    """Largest NDVI decline over a leak (article: 0.1-0.3)."""
    nir_reflectance: float = 0.30
    """Sentinel-2 B08 reflectance used to back out B04 from NDVI (assumption)."""
    coherence_min: float = 0.7
    """Lowest baseline coherence (article: 0.7-0.9)."""
    coherence_max: float = 0.9
    """Highest baseline coherence (article: 0.7-0.9)."""
    coherence_leak_min: float = 0.3
    """Lowest coherence over a leak (article: 0.3-0.5)."""
    coherence_leak_max: float = 0.5
    """Highest coherence over a leak (article: 0.3-0.5)."""
    n_leak_tiles: int = 3
    """Tiles that start leaking during the simulation (assumption)."""
    leak_onset_days_before_end: int = 0
    """Leaks begin this many days before ``end_date``; 0 = a leak that starts on the
    scored day, the case the daily alerts target (assumption)."""
    leak_age_check_days: tuple[int, ...] = (0, 5, 10)
    """Leak ages, days, re-simulated to show how leak age changes the leak tiles' score."""

    @property
    def start_date(self) -> dt.date:
        """First simulated day."""
        return self.end_date - dt.timedelta(days=self.n_days - 1)


@dataclass(frozen=True)
class ScoringConfig:
    """Silver and gold settings from the article's SQL (Steps 4-6)."""

    qa_min: float = 0.5
    """TROPOMI rows need qa_value above this (t.qa_value > 0.5)."""
    min_obs_per_tile: int = 3
    """TROPOMI tile-days need at least this many observations (HAVING COUNT(*) >= 3)."""
    baseline_window_days: int = 30
    """Baseline uses dates on or after end_date minus this many days."""
    min_baseline_days: int = 15
    """Tiles need this many distinct baseline dates (HAVING COUNT(DISTINCT date) >= 15)."""
    score_window_days: int = 7
    """Scores are written for dates on or after end_date minus this many days."""
    ch4_sigma_nullif_ppb: float = 10.0
    """Second argument of NULLIF(ch4_sigma_ppb, 10): a sigma equal to it becomes NULL."""
    ndvi_sigma_nullif: float = 0.05
    """Second argument of NULLIF(ndvi_sigma, 0.05)."""
    coh_sigma_nullif: float = 0.1
    """Second argument of NULLIF(coh_sigma, 0.1)."""
    weights: dict[str, float] = field(
        default_factory=lambda: {"z_ch4": 0.50, "z_ndvi_decline": 0.30, "z_coh_loss": 0.20}
    )
    """Composite leak-score weight per sensor z-score (article: 50/30/20)."""
    alert_threshold_sigma: float = 3.0
    """Alerts need leak_score above this (generate_daily_alerts threshold=3.0)."""
    sensor_threshold_sigma: float = 2.0
    """Alerts also need one sensor z-score above this (z > 2.0)."""
    top_alerts_shown: int = 10
    """Alerts written to the report (article: top 10)."""
    stats_quantile: float = 0.95
    """Quantile reported in the leak-score statistics (article: 95th percentile)."""


@dataclass(frozen=True)
class FigureConfig:
    """Settings of the article's two figures (repo script ``14_satellite_leak_visualizations``)."""

    seed: int = 42
    """Seed for both figures (np.random.seed(42) in the original script)."""
    start_date: dt.date = dt.date(2024, 1, 1)
    """First day of the methane time series."""
    n_days: int = 90
    """Length of the methane time series, days."""
    background_ppb: float = 1850.0
    """Mean methane level, ppb."""
    seasonal_amplitude_ppb: float = 20.0
    """Amplitude of the annual cycle, ppb."""
    days_per_year: float = 365.0
    """Period of the annual cycle, days."""
    noise_sd_ppb: float = 15.0
    """Daily methane scatter, ppb."""
    leak_day_indices: tuple[int, ...] = (25, 26, 27, 28, 58, 59, 60)
    """Days (0-based) that receive a leak enhancement."""
    leak_min_ppb: float = 150.0
    """Smallest leak enhancement in the figure, ppb."""
    leak_max_ppb: float = 300.0
    """Largest leak enhancement in the figure, ppb."""
    window_days: int = 14
    """Rolling window of the anomaly kernel, days."""
    sigma_mult: float = 3.0
    """Anomaly threshold in rolling standard deviations."""
    annotated_day_index: int = 26
    """Day the "Potential Leak Event" arrow points to."""
    annotation_text_day_index: int = 40
    """Day where the annotation text sits."""
    annotation_offset_ppb: float = 200.0
    """Vertical offset of the annotation text, ppb."""
    grid_points: int = 100
    """Grid points per axis in the fusion figure."""
    grid_half_width_km: float = 2.0
    """Fusion grid spans +/- this many km."""
    leak_x_km: float = 0.5
    """Leak easting in the fusion figure, km."""
    leak_y_km: float = 0.3
    """Leak northing in the fusion figure, km."""
    tropomi_peak_ppb: float = 300.0
    """Peak methane enhancement, ppb."""
    tropomi_scale_km2: float = 0.8
    """Gaussian plume width term for methane, km^2."""
    tropomi_noise_ppb: float = 20.0
    """Methane noise, ppb."""
    ndvi_peak_drop: float = 0.3
    """Peak NDVI decline."""
    ndvi_scale_km2: float = 0.4
    """Gaussian width term for NDVI, km^2."""
    ndvi_noise: float = 0.05
    """NDVI noise."""
    ndvi_clip: tuple[float, float] = (-0.3, 0.1)
    """NDVI change clip range."""
    coherence_peak_drop: float = 0.4
    """Peak coherence loss."""
    coherence_scale_km2: float = 0.3
    """Gaussian width term for coherence, km^2."""
    coherence_noise: float = 0.06
    """Coherence noise."""
    coherence_clip: tuple[float, float] = (-0.4, 0.1)
    """Coherence change clip range."""
    fusion_weights: tuple[float, float, float] = (0.5, 0.25, 0.25)
    """Weights of normalised CH4, NDVI and coherence in the published fusion panel."""
    fusion_contour_pct: float = 60.0
    """High-confidence contour level in the fusion panel, percent."""
    contour_levels: int = 15
    """Filled-contour levels per panel."""


# Immutable default instances, usable as function argument defaults.
DEFAULT_TROPOMI = TropomiConfig()
DEFAULT_CORRIDOR = CorridorConfig()
DEFAULT_SCORING = ScoringConfig()
DEFAULT_FIGURE = FigureConfig()
