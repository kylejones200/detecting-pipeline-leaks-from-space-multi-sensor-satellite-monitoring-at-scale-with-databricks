"""Command line entry point: run the bronze-silver-gold pipeline and draw the figures."""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_leaks.bronze import generate_article_tropomi, generate_corridor
from pipeline_leaks.config import (
    CELL_ID,
    CH4,
    DATE,
    DEFAULT_FIGURE,
    FIGURE_DIR,
    FUSION_FIGURE_NAME,
    METHANE_FIGURE_NAME,
    OUTPUT_LOG,
    REPO_ROOT,
    SIMULATED_BANNER,
    SIMULATION_NOTE,
    CorridorConfig,
    FigureConfig,
    ScoringConfig,
    TropomiConfig,
)
from pipeline_leaks.duckdb_impl import run_duckdb_pipeline
from pipeline_leaks.medallion import GoldTables, build_gold, build_silver
from pipeline_leaks.plotting import (
    plot_methane_detection,
    plot_multi_sensor_fusion,
    simulate_fusion_grids,
    simulate_methane_series,
)

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
SENSOR_MEANS = {"CH4": "ch4_mean_ppb", "NDVI": "ndvi_mean", "coherence": "coh_mean"}
PARITY_TOLERANCE = 1e-9  # largest |pandas - DuckDB| leak_score accepted as equal
RULE_WIDTH = 70  # width of the "=" rule under the alert banner, as in the article

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; defaults come from the config dataclasses.

    Returns:
        Configured parser.
    """
    corridor = CorridorConfig()
    scoring = ScoringConfig()
    parser = argparse.ArgumentParser(
        prog="python -m pipeline_leaks",
        description="Multi-sensor pipeline leak scoring on simulated satellite data.",
    )
    parser.add_argument("--seed", type=int, default=corridor.seed, help="corridor seed")
    parser.add_argument(
        "--end-date",
        type=dt.date.fromisoformat,
        default=corridor.end_date,
        help="last simulated day, used as CURRENT_DATE (YYYY-MM-DD)",
    )
    parser.add_argument("--n-days", type=int, default=corridor.n_days, help="days simulated")
    parser.add_argument(
        "--alert-threshold",
        type=float,
        default=scoring.alert_threshold_sigma,
        help="leak_score above which a tile alerts, sigma",
    )
    parser.add_argument(
        "--figure-dir", type=Path, default=FIGURE_DIR, help="directory for the two figures"
    )
    parser.add_argument("--no-figures", action="store_true", help="skip drawing figures")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
    )
    return parser


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)  # basicConfig leaves the level alone once handlers exist
    if file_handler not in root.handlers:
        root.addHandler(file_handler)
    return file_handler


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def report_article_tropomi(corridor_config: CorridorConfig) -> None:
    """Log the article's Step 3 summary for its synthetic TROPOMI generator.

    Args:
        corridor_config: Supplies the date range.
    """
    tropomi = generate_article_tropomi(corridor_config.start_date, corridor_config.end_date)
    logger.info("Step 3: article TROPOMI generator (seed %d)", TropomiConfig().seed)
    logger.info("Ingested TROPOMI CH4: %d observations", len(tropomi))
    logger.info(
        "  Date range: %s to %s",
        tropomi[DATE].min().date(),
        tropomi[DATE].max().date(),
    )
    logger.info("  CH4 range: %.1f to %.1f ppb", tropomi[CH4].min(), tropomi[CH4].max())


def report_statistics(stats: dict[str, float]) -> None:
    """Log the leak-score statistics block in the article's format.

    Args:
        stats: Output of :func:`pipeline_leaks.medallion.summarize_scores`.
    """
    logger.info("Leak Score Statistics (as-of day):")
    logger.info("  Total tiles monitored: %s", f"{int(stats['total_tiles']):,}")
    logger.info("  Mean score: %.2f", stats["mean_score"])
    logger.info("  Std dev: %.2f", stats["std_score"])
    logger.info("  Max score: %.2f", stats["max_score"])
    logger.info("  95th percentile: %.2f", stats["p95_score"])


def report_alerts(gold: GoldTables, config: ScoringConfig) -> None:
    """Log the alert block in the article's format (top alerts only).

    Args:
        gold: Gold tables.
        config: Settings (how many alerts to show).
    """
    if gold.alerts.empty:
        logger.info("No leak alerts above threshold")
        return
    logger.info("%d LEAK ALERTS GENERATED", len(gold.alerts))
    logger.info("=" * RULE_WIDTH)
    for alert in gold.alerts.head(config.top_alerts_shown).itertuples():
        logger.info("Priority #%d: Cell %s", alert.priority_rank, alert.cell_id)
        logger.info("  Leak Score: %.2fσ", alert.leak_score)
        logger.info("  CH4: %.1f ppb (z=%.2f)", alert.ch4_mean_ppb, alert.z_ch4)
        logger.info("  NDVI: %.3f (z_decline=%.2f)", alert.ndvi_mean, alert.z_ndvi_decline)
        logger.info("  Coherence: %.3f (z_loss=%.2f)", alert.coh_mean, alert.z_coh_loss)


def report_parity(pandas_gold: GoldTables, duck_gold: GoldTables) -> None:
    """Log how closely the DuckDB SQL matches the pandas implementation.

    Args:
        pandas_gold: Gold tables from pandas.
        duck_gold: Gold tables from DuckDB.
    """
    diff = np.abs(
        pandas_gold.scores["leak_score"].to_numpy() - duck_gold.scores["leak_score"].to_numpy()
    )
    same_alerts = pandas_gold.alerts[CELL_ID].tolist() == duck_gold.alerts[CELL_ID].tolist()
    # DuckDB's parallel aggregation changes the last bits from run to run, so the log
    # reports agreement within a tolerance rather than the raw difference.
    within = bool(len(diff)) and float(diff.max()) < PARITY_TOLERANCE
    logger.info(
        "DuckDB vs pandas: %d score rows each, leak_score agrees within %.0e: %s, same alerts: %s",
        len(duck_gold.scores),
        PARITY_TOLERANCE,
        "yes" if within else "no",
        "yes" if same_alerts else "no",
    )


def report_z_ceiling(features: pd.DataFrame, as_of: dt.date, scoring: ScoringConfig) -> None:
    """Log the largest z-score each sensor can reach with one outlier in its baseline.

    The baseline window includes the scored day, so a single outlier among ``n``
    population-sigma baseline values has a z-score of at most ``sqrt(n - 1)``.

    Args:
        features: silver.multisensor_features.
        as_of: The day treated as CURRENT_DATE.
        scoring: Scoring settings (baseline window).
    """
    start = pd.Timestamp(as_of - dt.timedelta(days=scoring.baseline_window_days))
    window = features[features[DATE] >= start]
    parts = []
    for label, column in SENSOR_MEANS.items():
        n = int(window.groupby(CELL_ID)[column].count().median())
        parts.append(f"{label} n={n} -> {np.sqrt(n - 1):.2f}")
    logger.info("Largest possible z with one outlier (median baseline dates): %s", "; ".join(parts))


def score_leak_tiles(corridor_config: CorridorConfig, scoring: ScoringConfig) -> pd.Series:
    """Simulate the corridor and return the leak tiles' scores on the as-of day.

    Args:
        corridor_config: Corridor settings.
        scoring: Scoring settings.

    Returns:
        leak_score of each simulated leak tile on ``end_date``.
    """
    corridor = generate_corridor(corridor_config)
    features = build_silver(corridor, scoring, corridor_config.tile_deg)
    scores = build_gold(features, corridor_config.end_date, scoring).scores
    today = scores[scores[DATE] == pd.Timestamp(corridor_config.end_date)]
    return today.loc[today[CELL_ID].isin(corridor.leak_cells), "leak_score"]


def report_leak_age_check(corridor_config: CorridorConfig, scoring: ScoringConfig) -> None:
    """Log the leak tiles' scores when the same leaks started earlier.

    Args:
        corridor_config: Corridor settings.
        scoring: Scoring settings.
    """
    for age in corridor_config.leak_age_check_days:
        scores = score_leak_tiles(replace(corridor_config, leak_onset_days_before_end=age), scoring)
        logger.info(
            "Leak age %2d days: leak-tile scores %s",
            age,
            ", ".join(f"{value:.2f}" for value in scores),
        )


def run_pipeline(corridor_config: CorridorConfig, scoring: ScoringConfig) -> None:
    """Simulate the corridor, run silver and gold in pandas and DuckDB, and log results.

    Args:
        corridor_config: Corridor settings.
        scoring: Scoring settings.
    """
    corridor = generate_corridor(corridor_config)
    logger.info(
        "Step 2: %d tiles of %.4f deg in a %.4f deg buffer around a %d-vertex pipeline",
        len(corridor.tiles),
        corridor_config.tile_deg,
        corridor_config.buffer_deg,
        len(corridor_config.vertices_lon_lat),
    )
    logger.info(
        "Simulated leaks: %s from %s",
        ", ".join(corridor.leak_cells),
        corridor.leak_onset,
    )
    as_of = corridor_config.end_date
    features = build_silver(corridor, scoring, corridor_config.tile_deg)
    gold = build_gold(features, as_of, scoring)
    logger.info(
        "Step 4: silver.multisensor_features %d tile-days (%s to %s)",
        len(features),
        features[DATE].min().date(),
        features[DATE].max().date(),
    )
    logger.info(
        "Step 5: %d tile baselines, %d scored tile-days, CURRENT_DATE = %s",
        len(gold.baselines),
        len(gold.scores),
        as_of,
    )
    report_statistics(gold.stats)
    report_alerts(gold, scoring)
    found = sorted(set(gold.alerts[CELL_ID]) & set(corridor.leak_cells))
    logger.info(
        "Simulated leak tiles among alerts: %d of %d; other alerts: %d",
        len(found),
        len(corridor.leak_cells),
        len(gold.alerts) - len(found),
    )
    today = gold.scores[gold.scores[DATE] == pd.Timestamp(as_of)]
    ranks = today["leak_score"].rank(ascending=False, method="min")[
        today[CELL_ID].isin(corridor.leak_cells)
    ]
    logger.info(
        "Simulated leak tiles rank %s of %d tiles by leak_score",
        ", ".join(str(int(rank)) for rank in sorted(ranks)),
        len(today),
    )
    report_z_ceiling(features, as_of, scoring)
    report_leak_age_check(corridor_config, scoring)
    _, duck_gold = run_duckdb_pipeline(corridor, as_of, scoring, corridor_config.tile_deg)
    report_parity(gold, duck_gold)


def draw_figures(figure_dir: Path, config: FigureConfig = DEFAULT_FIGURE) -> None:
    """Draw the article's two figures and log the anomaly count.

    Args:
        figure_dir: Output directory.
        config: Figure settings.
    """
    series = simulate_methane_series(config)
    methane_path = plot_methane_detection(series, figure_dir / METHANE_FIGURE_NAME, config)
    logger.info("Figure 1: detected anomalies n=%d", int(series.anomalies.sum()))
    fusion_path = plot_multi_sensor_fusion(
        simulate_fusion_grids(config), figure_dir / FUSION_FIGURE_NAME, config
    )
    logger.info("Wrote %s and %s", display_path(methane_path), display_path(fusion_path))


def run(args: argparse.Namespace) -> int:
    """Run the report with parsed arguments.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    corridor_config = replace(
        CorridorConfig(), seed=args.seed, end_date=args.end_date, n_days=args.n_days
    )
    scoring = replace(ScoringConfig(), alert_threshold_sigma=args.alert_threshold)
    logger.info("%s", SIMULATED_BANNER)
    logger.info("%s", SIMULATION_NOTE)
    report_article_tropomi(corridor_config)
    run_pipeline(corridor_config, scoring)
    if not args.no_figures:
        draw_figures(args.figure_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging and run.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        return run(args)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
