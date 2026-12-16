import pytest
from kronos_lab.metrics import drift_forecast, paired_bootstrap, score_forecast, zero_return


def test_zero_return_and_drift_baselines():
    assert zero_return([10, 11, 12], 2) == [12, 12]
    assert drift_forecast([10, 11, 12], 1)[0] == pytest.approx(12 * (1.2 ** 0.5))


def test_perfect_forecast_has_zero_error():
    score = score_forecast([11, 12], [11, 12], 10)
    assert score["mean_abs_log_return_error"] == pytest.approx(0)
    assert score["close_level_ape"] == pytest.approx(0)


def test_bootstrap_is_deterministic_and_ordered():
    a = paired_bootstrap([1, 2, 3, 4], seed=7, replicates=500)
    assert a == paired_bootstrap([1, 2, 3, 4], seed=7, replicates=500)
    assert a["low_95"] <= a["mean"] <= a["high_95"]


def test_invalid_forecasts_fail():
    with pytest.raises(ValueError):
        score_forecast([], [], 1)
