"""Time the Python anomaly kernel against the Rust port and check they agree.

Build the extension first:
    uv run --with maturin maturin develop --release -m rust/py/Cargo.toml
then run:
    uv run python benchmark_rust.py
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time

import numpy as np

from pipeline_leaks.kernel import DEFAULT_SIGMA_MULT, DEFAULT_WINDOW_DAYS, flag_rolling_anomalies

RUST_MODULE = (
    "detecting_pipeline_leaks_from_space_multi_sensor_satellite_monitoring_at_scale"
    "_with_databricks_rs"
)
SERIES_LENGTH = 5000  # samples in the benchmark series
ITERATIONS = 2000  # kernel calls timed per implementation
CHECK_LENGTH = 200  # samples compared between Python and Rust
SIGNAL_STEP = 0.01  # radians per sample of the sine test signal
SIGNAL_OFFSET_PPB = 2.0  # offset that keeps the test signal positive
NOISE_SD = 0.05  # noise added to the test signal
SEED = 0
RELATIVE_TOLERANCE = 1e-10

logger = logging.getLogger(__name__)


def build_signal(n: int) -> np.ndarray:
    """Return a seeded noisy sine series for timing.

    Args:
        n: Number of samples.

    Returns:
        Contiguous float64 array.
    """
    noise = np.random.default_rng(SEED).normal(0.0, NOISE_SD, n)
    return np.ascontiguousarray(np.sin(np.arange(n) * SIGNAL_STEP) + SIGNAL_OFFSET_PPB + noise)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and log timings and the correctness check.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=SERIES_LENGTH)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args(argv)
    signal = build_signal(args.n)
    start = time.perf_counter()
    for _ in range(args.iterations):
        flag_rolling_anomalies(signal)
    python_seconds = time.perf_counter() - start
    try:
        rust = importlib.import_module(RUST_MODULE)
    except ImportError:
        logger.info("Python %.3fs (Rust extension not built; see module docstring)", python_seconds)
        return 0
    rust_seconds = rust.bench_kernel_py(
        signal, DEFAULT_WINDOW_DAYS, DEFAULT_SIGMA_MULT, args.iterations
    )
    logger.info(
        "Python %.3fs Rust %.3fs speedup %.1fx",
        python_seconds,
        rust_seconds,
        python_seconds / rust_seconds,
    )
    head = signal[:CHECK_LENGTH]
    np.testing.assert_allclose(
        flag_rolling_anomalies(head),
        rust.rolling_anomaly_flags_py(head, DEFAULT_WINDOW_DAYS, DEFAULT_SIGMA_MULT),
        rtol=RELATIVE_TOLERANCE,
    )
    logger.info("Correctness: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
