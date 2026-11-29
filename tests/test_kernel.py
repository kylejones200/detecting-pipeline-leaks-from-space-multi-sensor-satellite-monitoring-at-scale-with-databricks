"""Rolling anomaly kernel and the article's methane figure."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from pipeline_leaks.kernel import compute_rolling_mean, compute_rolling_std, flag_rolling_anomalies
from pipeline_leaks.plotting import simulate_methane_series


def test_rolling_mean_is_exact_in_the_interior_and_zero_padded_at_the_ends():
    series = np.full(50, 10.0)
    mean = compute_rolling_mean(series, 14)
    assert np.allclose(mean[10:40], 10.0)
    assert mean[0] < 10.0 and mean[-1] < 10.0


def test_rolling_std_uses_the_two_sided_slice():
    series = np.arange(10, dtype=float)
    std = compute_rolling_std(series, 2)
    assert std[5] == pytest.approx(series[3:7].std())


def test_a_single_spike_is_flagged():
    rng = np.random.default_rng(0)
    series = 1850 + rng.normal(0, 1, 120)
    series[60] += 500
    flags = flag_rolling_anomalies(series, window=14, sigma_mult=3.0)
    assert flags[60] == 1.0
    assert flags[20:100].sum() == 1.0


def test_methane_figure_detects_thirteen_anomalies_as_published():
    # The published figure's legend reads "Detected Anomalies (n=13)".
    series = simulate_methane_series()
    assert int(series.anomalies.sum()) == 13
    assert len(series.dates) == 90


def test_rust_port_matches_python_kernel():
    rust = pytest.importorskip(
        "detecting_pipeline_leaks_from_space_multi_sensor_satellite_monitoring_at_scale_with_databricks_rs"
    )
    series = np.ascontiguousarray(simulate_methane_series().methane)
    assert np.array_equal(
        flag_rolling_anomalies(series), rust.rolling_anomaly_flags_py(series, 14, 3.0)
    )
    assert importlib.util.find_spec(rust.__name__) is not None
