"""The article's two figures: methane anomaly time series and multi-sensor fusion maps."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline_leaks.config import DEFAULT_FIGURE, STYLE_PATH, FigureConfig  # noqa: E402
from pipeline_leaks.kernel import compute_rolling_mean, compute_rolling_std  # noqa: E402

logger = logging.getLogger(__name__)

ANOMALY_COLOR = "#FF4136"  # red rings around detected anomalies, as published
FUSION_CONTOUR_COLOR = "cyan"
METHANE_FIGSIZE_IN = (12, 6)
FUSION_FIGSIZE_IN = (14, 10)


@dataclass(frozen=True)
class MethaneSeries:
    """Simulated daily methane series and its rolling anomaly test.

    Attributes:
        dates: Daily timestamps.
        methane: Methane values, ppb.
        rolling_mean: Centred rolling mean, ppb.
        threshold: Rolling mean + sigma_mult x rolling std, ppb.
        anomalies: True where methane exceeds the threshold.
    """

    dates: pd.DatetimeIndex
    methane: np.ndarray
    rolling_mean: np.ndarray
    threshold: np.ndarray
    anomalies: np.ndarray


@dataclass(frozen=True)
class FusionGrids:
    """Simulated sensor maps on a square grid around one leak.

    Attributes:
        x: Easting grid, km.
        y: Northing grid, km.
        tropomi: Methane enhancement, ppb.
        ndvi: NDVI change.
        coherence: Coherence change.
        fused: Weighted, normalised score, percent.
    """

    x: np.ndarray
    y: np.ndarray
    tropomi: np.ndarray
    ndvi: np.ndarray
    coherence: np.ndarray
    fused: np.ndarray


def simulate_methane_series(config: FigureConfig = DEFAULT_FIGURE) -> MethaneSeries:
    """Simulate 90 days of methane with two leak episodes and flag anomalies.

    Draw order matches the original figure script (``np.random.seed(42)``).

    Args:
        config: Figure settings.

    Returns:
        The series, its rolling statistics and anomaly flags.
    """
    rng = np.random.RandomState(config.seed)
    days = np.arange(config.n_days)
    methane = (
        config.background_ppb
        + config.seasonal_amplitude_ppb * np.sin(days * 2 * np.pi / config.days_per_year)
        + rng.randn(config.n_days) * config.noise_sd_ppb
    )
    for index in config.leak_day_indices:
        methane[index] += rng.uniform(config.leak_min_ppb, config.leak_max_ppb)
    rolling_mean = compute_rolling_mean(methane, config.window_days)
    threshold = rolling_mean + config.sigma_mult * compute_rolling_std(methane, config.window_days)
    return MethaneSeries(
        dates=pd.date_range(config.start_date, periods=config.n_days, freq="D"),
        methane=methane,
        rolling_mean=rolling_mean,
        threshold=threshold,
        anomalies=methane > threshold,
    )


def simulate_fusion_grids(config: FigureConfig = DEFAULT_FIGURE) -> FusionGrids:
    """Simulate TROPOMI, Sentinel-2 and Sentinel-1 maps around one leak and fuse them.

    Args:
        config: Figure settings.

    Returns:
        The three sensor grids and the fused score.
    """
    rng = np.random.RandomState(config.seed)
    n = config.grid_points
    axis = np.linspace(-config.grid_half_width_km, config.grid_half_width_km, n)
    x, y = np.meshgrid(axis, axis)
    dist_sq = (x - config.leak_x_km) ** 2 + (y - config.leak_y_km) ** 2
    tropomi = (
        np.exp(-dist_sq / config.tropomi_scale_km2) * config.tropomi_peak_ppb
        + rng.randn(n, n) * config.tropomi_noise_ppb
    )
    tropomi = np.clip(tropomi, 0, config.tropomi_peak_ppb)
    ndvi = (
        -np.exp(-dist_sq / config.ndvi_scale_km2) * config.ndvi_peak_drop
        + rng.randn(n, n) * config.ndvi_noise
    )
    ndvi = np.clip(ndvi, *config.ndvi_clip)
    coherence = (
        -np.exp(-dist_sq / config.coherence_scale_km2) * config.coherence_peak_drop
        + rng.randn(n, n) * config.coherence_noise
    )
    coherence = np.clip(coherence, *config.coherence_clip)
    w_ch4, w_ndvi, w_coh = config.fusion_weights
    fused = (
        w_ch4 * (tropomi - tropomi.min()) / (tropomi.max() - tropomi.min())
        + w_ndvi * np.abs(ndvi) / np.abs(ndvi).max()
        + w_coh * np.abs(coherence) / np.abs(coherence).max()
    ) * 100
    return FusionGrids(x=x, y=y, tropomi=tropomi, ndvi=ndvi, coherence=coherence, fused=fused)


def plot_methane_detection(series: MethaneSeries, path: Path, config: FigureConfig) -> Path:
    """Draw the methane time series with rolling mean, threshold and anomalies.

    Args:
        series: Output of :func:`simulate_methane_series`.
        path: PNG file to write.
        config: Figure settings (annotation position).

    Returns:
        ``path``.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=METHANE_FIGSIZE_IN)
    ax.plot(
        series.dates,
        series.methane,
        "o-",
        color="black",
        linewidth=1,
        markersize=3,
        markerfacecolor="white",
        label="TROPOMI CH₄ Observations",
        zorder=3,
    )
    ax.plot(
        series.dates,
        series.rolling_mean,
        "--",
        color="black",
        linewidth=2,
        label=(f"{config.window_days}-Day Rolling Mean"),
    )
    ax.plot(
        series.dates,
        series.threshold,
        ":",
        color="black",
        linewidth=2,
        label=(f"Anomaly Threshold (μ + {config.sigma_mult:g}σ)"),
    )
    ax.scatter(
        series.dates[series.anomalies],
        series.methane[series.anomalies],
        s=150,
        facecolors="none",
        edgecolors=ANOMALY_COLOR,
        linewidths=3,
        label=f"Detected Anomalies (n={int(series.anomalies.sum())})",
        zorder=4,
    )
    day = config.annotated_day_index
    ax.annotate(
        "Potential Leak Event",
        xy=(series.dates[day], series.methane[day]),
        xytext=(
            series.dates[config.annotation_text_day_index],
            series.methane[day] + config.annotation_offset_ppb,
        ),
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.5},
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "black"},
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("CH₄ Column Density (ppb)")
    ax.set_title("Pipeline Leak Detection from TROPOMI Methane Data", loc="left")
    ax.legend(loc="upper left")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_fusion_panel(ax: plt.Axes, grids: FusionGrids, values: np.ndarray, panel: dict) -> None:
    """Draw one filled-contour panel with the leak marker and a colour bar.

    Args:
        ax: Axes to draw on.
        grids: Grid coordinates.
        values: Values to contour.
        panel: Title, colour map and colour-bar label.
    """
    image = ax.contourf(grids.x, grids.y, values, levels=panel["levels"], cmap=panel["cmap"])
    ax.plot(panel["leak"][0], panel["leak"][1], "k*", markersize=20, label="Pipeline Location")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.set_title(panel["title"])
    ax.legend(loc="upper right")
    colorbar = plt.colorbar(image, ax=ax)
    colorbar.set_label(panel["label"])
    colorbar.outline.set_visible(False)


def plot_multi_sensor_fusion(grids: FusionGrids, path: Path, config: FigureConfig) -> Path:
    """Draw the four-panel TROPOMI / Sentinel-2 / Sentinel-1 / fused figure.

    Args:
        grids: Output of :func:`simulate_fusion_grids`.
        path: PNG file to write.
        config: Figure settings.

    Returns:
        ``path``.
    """
    plt.style.use(STYLE_PATH)
    fig, axes = plt.subplots(2, 2, figsize=FUSION_FIGSIZE_IN)
    leak = (config.leak_x_km, config.leak_y_km)
    panels = [
        (grids.tropomi, "TROPOMI Methane\n(5.5 km resolution)", "YlOrRd", "ΔCH₄ (ppb)"),
        (grids.ndvi, "Sentinel-2 NDVI Change\n(10 m resolution)", "RdYlGn", "ΔNDVI"),
        (
            grids.coherence,
            "Sentinel-1 Coherence Change\n(10 m resolution)",
            "RdYlGn",
            "Δ Coherence",
        ),
        (
            grids.fused,
            "Fused Detection Score\n(Multi-Sensor Integration)",
            "hot_r",
            "Leak Confidence (%)",
        ),
    ]
    for ax, (values, title, cmap, label) in zip(axes.ravel(), panels, strict=True):
        plot_fusion_panel(
            ax,
            grids,
            values,
            {
                "title": title,
                "cmap": cmap,
                "label": label,
                "leak": leak,
                "levels": config.contour_levels,
            },
        )
    axes[1, 1].contour(
        grids.x,
        grids.y,
        grids.fused,
        levels=[config.fusion_contour_pct],
        colors=FUSION_CONTOUR_COLOR,
        linewidths=3,
        linestyles="--",
    )
    fig.suptitle("Multi-Sensor Fusion for Pipeline Leak Detection", fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
