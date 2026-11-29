"""End-to-end CLI run on a temporary output log."""

from __future__ import annotations

from pipeline_leaks.cli import main


def test_cli_writes_a_reproducible_log_and_figures(tmp_path):
    log_a = tmp_path / "a.log"
    log_b = tmp_path / "b.log"
    assert main(["--output-log", str(log_a), "--figure-dir", str(tmp_path / "fig")]) == 0
    assert main(["--output-log", str(log_b), "--no-figures"]) == 0
    text = log_a.read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("SIMULATED")
    assert "Ingested TROPOMI CH4: 4500 observations" in text  # 45 days x 100 per day
    assert "Leak Score Statistics" in text
    assert "same alerts: yes" in text
    assert "Figure 1: detected anomalies n=13" in text
    assert (tmp_path / "fig" / "methane_detection.png").stat().st_size > 0
    assert (tmp_path / "fig" / "multi_sensor_fusion.png").stat().st_size > 0
    # Everything before the figure lines is identical between the two runs.
    figure_free_a = [line for line in text.splitlines() if not line.startswith(("Figure", "Wrote"))]
    assert figure_free_a == log_b.read_text(encoding="utf-8").splitlines()
