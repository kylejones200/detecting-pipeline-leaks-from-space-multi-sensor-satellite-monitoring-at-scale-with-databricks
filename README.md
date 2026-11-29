# Detecting Pipeline Leaks from Space: Multi-Sensor Satellite Monitoring at Scale with Databricks

Companion code for the Medium article
[Detecting Pipeline Leaks from Space: Multi-Sensor Satellite Monitoring at Scale with Databricks](https://medium.com/@kyle-t-jones/detecting-pipeline-leaks-from-space-multi-sensor-satellite-monitoring-at-scale-with-databricks-6d28bc1e4eea)
(published 2025-10-24). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

A medallion (Bronze/Silver/Gold) pipeline that scores 250 m tiles along a pipeline right-of-way
for leak signatures from three satellites:

- **TROPOMI** methane enhancement (column-averaged CH4, ppb),
- **Sentinel-2** NDVI decline (vegetation stress),
- **Sentinel-1** SAR coherence loss (surface change).

Silver aggregates each sensor per tile and day. Gold builds 30-day per-tile baselines, turns
each sensor into a z-score (NDVI and coherence inverted so a decline is positive), combines
them as `0.5 z_ch4 + 0.3 z_ndvi_decline + 0.2 z_coh_loss`, and raises an alert when the
score is above 3 and at least one sensor is above 2.

The article's code runs on Databricks (PySpark, Apache Sedona, Mosaic, Unity Catalog). This
repo runs the same steps locally: pandas for the reference implementation and DuckDB for the
article's SQL, with a parity test between them.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m pipeline_leaks     # report + figures/; also writes output.log
uv run pytest -q
```

Options (defaults are the article's values): `--seed`, `--end-date` (plays the role of
`CURRENT_DATE`), `--n-days`, `--alert-threshold`, `--figure-dir`, `--no-figures`,
`--output-log`. Every setting, with its unit, is in `src/pipeline_leaks/config.py`.

## Results

`uv run python -m pipeline_leaks` writes [`output.log`](output.log):

```
Ingested TROPOMI CH4: 4500 observations
Step 2: 768 tiles of 0.0025 deg in a 0.0045 deg buffer around a 3-vertex pipeline
Leak Score Statistics (as-of day):
  Total tiles monitored: 768
  Mean score: 0.02
  Std dev: 0.63
  Max score: 2.74
  95th percentile: 1.10
No leak alerts above threshold
Simulated leak tiles rank 1, 2, 3 of 768 tiles by leak_score
Largest possible z with one outlier (median baseline dates): CH4 n=31 -> 5.48; NDVI n=7 -> 2.45; coherence n=6 -> 2.24
Leak age  0 days: leak-tile scores 2.18, 2.74, 2.24
Leak age  5 days: leak-tile scores 1.37, 1.72, 1.44
Leak age 10 days: leak-tile scores 0.94, 1.20, 0.94
Figure 1: detected anomalies n=13
```

Compared with the article:

| Quantity | Article | This code |
|---|---|---|
| Methane figure, detected anomalies | n=13 | n=13 |
| Tiles monitored | 8,450 | 768 |
| Mean / std / max / 95th percentile score | 0.12 / 0.87 / 5.23 / 1.64 | 0.02 / 0.63 / 2.74 / 1.10 |
| Alerts | 12 | 0 |
| Spark version, Sedona UDF count (Step 1) | 3.5.0, 127 | not run (needs Databricks) |
| Precision/recall of fused vs CH4-only | 85% / 70% vs 60% | not computed (no code in the article) |

The article labels its alert block "Output (example)"; its Sentinel-2 and Sentinel-1 ingest
functions are not implemented, so the alert numbers come from a different, unpublished
corridor. Here the three simulated leak tiles score highest of all 768 tiles but stay under
the 3σ alert line. The baseline window (30 days) includes the scored day, so with one outlier
among `n` baseline dates a z-score cannot exceed `sqrt(n - 1)`: 2.45 for NDVI with a 5-day
revisit and 2.24 for coherence with a 6-day revisit. Older leaks also enter their own baseline,
which lowers their score further (the leak-age lines).

## Article section to code

| Article section | Code |
|---|---|
| Step 1: Initialize Databricks Environment | not reproduced locally (Spark/Sedona/Mosaic session) |
| Step 2: Define Pipeline Corridor and Buffer | `bronze.build_row_tiles`, `bronze.measure_distance_to_line` |
| Step 3: Ingest Satellite Data (Bronze) | `bronze.generate_article_tropomi` (the article's generator), `bronze.generate_corridor` (all three sensors) |
| Step 4: Feature Engineering (Silver) | `medallion.build_tropomi_features`, `build_optical_features`, `build_sar_features`, `merge_features`; SQL in `duckdb_impl.build_silver_sql` |
| Step 5: Anomaly Detection (Gold) | `medallion.compute_baselines`, `medallion.score_tiles`; SQL in `duckdb_impl.build_gold_sql` |
| Step 6: Visualization and Alerting | `medallion.summarize_scores`, `medallion.select_alerts`, `cli.report_statistics`, `cli.report_alerts` |
| Figures | `plotting.simulate_methane_series` + `plot_methane_detection`, `plotting.simulate_fusion_grids` + `plot_multi_sensor_fusion` |
| All steps | `config.py` dataclasses, `cli.run` (`python -m pipeline_leaks`) |

Local stand-ins for Databricks features: `ST_Intersects` with square grid cells becomes a
match on `floor(lon / tile)` and `floor(lat / tile)`; `CURRENT_DATE` becomes `--end-date`;
the scoring SQL keeps the article's `NULLIF(sigma, value)` and also maps a zero sigma to NULL.

## Data

**SIMULATED.** No satellite files are read. Two seeded generators stand in:

- `generate_article_tropomi` is the article's Step 3 generator: 100 observations per day
  around 34° N, 102° W, background 1850 ± 30 ppb, 5% of observations raised by 20-80 ppb.
- `generate_corridor` draws a 3-vertex pipeline near the same point, tiles its 500 m buffer
  into 250 m cells, and simulates 45 days of all three sensors. Ranges come from the article's
  "Satellite Leak Signatures" section (methane 1850 ± 30 ppb with +20-80 ppb over leaks; NDVI
  drop 0.1-0.3; coherence 0.7-0.9 falling to 0.3-0.5; Sentinel-2 every 5 days, Sentinel-1
  every 6 days). Healthy NDVI (0.70 ± 0.05), the number of leaks (3) and their start day
  (the scored day) are this repo's assumptions. The NDVI drop is applied from the first leak
  day, without the 2-4 week lag the article describes.

Nothing is calibrated to the article's example output.

## Figures

The CLI draws both figures from the article in the shared style:

- [`figures/methane_detection.png`](figures/methane_detection.png) — rolling 14-day mean and
  μ + 3σ threshold on 90 days of simulated methane. Archive copy of the published image:
  [`figures/methane_detection-published.png`](figures/methane_detection-published.png).
  Same data and anomalies (n=13); the published version draws the mean and threshold in
  blue and red.
- [`figures/multi_sensor_fusion.png`](figures/multi_sensor_fusion.png) — simulated TROPOMI,
  Sentinel-2 and Sentinel-1 maps around one leak and their fused score. Archive copy:
  [`figures/multi_sensor_fusion-published.png`](figures/multi_sensor_fusion-published.png).
  Same data; panel titles use regular weight. The fused panel weights the sensors
  0.5/0.25/0.25, as in the published figure, while the scoring SQL uses 0.5/0.3/0.2.

All 13 anomalies sit at the two ends of the series (days 0-6 and 84-89), as in the published
image: `np.convolve(..., mode="same")` treats values beyond the ends as zeros, so the rolling
mean and threshold fall there. The injected leak days (25-28 and 58-60) stay under the
threshold because the rolling window around them includes the leak values themselves.

## Rust port

The rolling anomaly kernel behind the methane figure (`pipeline_leaks.kernel`) has a Rust
port with PyO3 bindings:

| Path | Role |
|------|------|
| `src/pipeline_leaks/kernel.py` | Python/NumPy reference kernel |
| `rust/core/` | Pure Rust library |
| `rust/py/` | PyO3 bindings (`rust/py/pyproject.toml` for maturin) |
| `rust/bench/` | Standalone Rust benchmark |
| `benchmark_rust.py` | Python vs Rust timing + correctness check |

```bash
# Rust-only benchmark
cd rust && cargo run --release -p detecting_pipeline_leaks_from_space_multi_sensor_satellite_monitoring_at_scale_with_databricks_bench

# Python vs Rust (PyO3)
uv run --with maturin maturin develop --release -m rust/py/Cargo.toml
uv run python benchmark_rust.py
```

On an Apple-silicon laptop, 200 iterations on 5,000 samples took 4.46 s in Python and
0.04 s in Rust (about 110x), with identical flags. `tests/test_kernel.py` compares the two
on the figure's series when the extension is installed.

## Running the article's Databricks code

The code in `article.md` needs a Databricks workspace (Mosaic, `dbutils`, Unity Catalog
tables). PySpark and Apache Sedona are declared in an optional dependency group:
`uv sync --group databricks` (needs a Java runtime). Mosaic (`import mosaic`) ships with
Databricks and is not installed here.

## Layout

```
article.md              the post as published
src/pipeline_leaks/     config.py, bronze.py, medallion.py (pandas), duckdb_impl.py (SQL),
                        kernel.py, plotting.py, cli.py (python -m pipeline_leaks)
tests/                  kernel, generators, silver/gold steps, pandas-DuckDB parity, CLI
figures/                generated figures and the published archive copies
rust/                   Rust port of the anomaly kernel
benchmark_rust.py       Python vs Rust benchmark
output.log              report from the last CLI run
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).
