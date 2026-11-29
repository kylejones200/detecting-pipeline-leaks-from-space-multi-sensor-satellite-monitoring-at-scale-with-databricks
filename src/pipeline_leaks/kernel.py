"""Rolling methane anomaly kernel used by the article's time-series figure.

``rust/core`` ports these functions line for line, and ``scripts/benchmark_rust.py``
times the two versions against each other.
"""

from __future__ import annotations

import numpy as np

DEFAULT_WINDOW_DAYS = 14  # rolling window of the article figure, days
DEFAULT_SIGMA_MULT = 3.0  # threshold in rolling standard deviations (mu + 3 sigma)


def compute_rolling_mean(methane: np.ndarray, window: int) -> np.ndarray:
    """Return a centred rolling mean via ``np.convolve(..., mode="same")``.

    Near the ends the window runs past the data and the missing values count as
    zeros, so the mean drops toward zero there (visible at both ends of the figure).

    Args:
        methane: Daily methane values, ppb.
        window: Window length, days.

    Returns:
        Rolling mean with the same length as ``methane``.
    """
    kernel = np.ones(window) / window
    return np.convolve(methane, kernel, mode="same")


def compute_rolling_std(methane: np.ndarray, window: int) -> np.ndarray:
    """Return the population standard deviation of ``methane[i - window : i + window]``.

    Args:
        methane: Daily methane values, ppb.
        window: Half-width of the slice, days.

    Returns:
        Rolling standard deviation with the same length as ``methane``.
    """
    n = len(methane)
    out = np.empty(n)
    for i in range(n):
        out[i] = methane[max(0, i - window) : min(n, i + window)].std()
    return out


def flag_rolling_anomalies(
    methane: np.ndarray,
    window: int = DEFAULT_WINDOW_DAYS,
    sigma_mult: float = DEFAULT_SIGMA_MULT,
) -> np.ndarray:
    """Flag days where methane exceeds rolling mean + ``sigma_mult`` x rolling std.

    Args:
        methane: Daily methane values, ppb.
        window: Rolling window, days.
        sigma_mult: Threshold in rolling standard deviations.

    Returns:
        Array of 1.0 (anomaly) and 0.0 with the same length as ``methane``.
    """
    values = np.asarray(methane, dtype=float)
    threshold = compute_rolling_mean(values, window) + sigma_mult * compute_rolling_std(
        values, window
    )
    return (values > threshold).astype(float)
