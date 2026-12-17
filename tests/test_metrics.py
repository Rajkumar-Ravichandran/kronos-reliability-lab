import math

import pytest

from kronos_lab.metrics import drift_forecast, path_bootstrap_interval, score_forecast, zero_return


def test_zero_return_and_drift_baselines():
    assert zero_return([10, 11, 12], 2) == [12, 12]
    assert drift_forecast([10, 11, 12], 1)[0] == pytest.approx(12 * (1.2 ** 0.5))


def test_perfect_forecast_has_zero_error():
    score = score_forecast([11, 12], [11, 12], 10)
    assert score["mean_abs_cumulative_log_return_error"] == pytest.approx(0)
    assert score["close_level_ape"] == pytest.approx(0)
    assert score["realized_variance_absolute_error"] == pytest.approx(0)


def test_realized_variance_error_uses_forecast_origin_and_close_to_close_returns():
    score = score_forecast([11, 10], [10, 10], 10)
    expected_actual_variance = math.log(11 / 10) ** 2 + math.log(10 / 11) ** 2
    assert score["realized_variance_absolute_error"] == pytest.approx(expected_actual_variance)


def test_bootstrap_is_deterministic_and_ordered():
    a = path_bootstrap_interval([1, 2, 3, 4], seed=7, replicates=500)
    assert a == path_bootstrap_interval([1, 2, 3, 4], seed=7, replicates=500)
    assert a["low_95"] <= a["mean"] <= a["high_95"]


def test_invalid_forecasts_fail():
    with pytest.raises(ValueError):
        score_forecast([], [], 1)


def test_nonfinite_context_and_invalid_horizons_fail():
    with pytest.raises(ValueError):
        zero_return([1, 2], 1.5)
    with pytest.raises(ValueError):
        score_forecast([1], [1], float("nan"))
    with pytest.raises(ValueError):
        path_bootstrap_interval([1, 2], seed=1, replicates=100.5)


def test_step_direction_metric_excludes_flat_actual_steps_and_penalizes_ties():
    score = score_forecast([10, 11, 11, 10], [10, 10, 10, 10], 10)
    assert score["step_directional_accuracy"] == pytest.approx(0.0)


def test_step_direction_metric_is_none_when_all_actual_steps_are_flat():
    score = score_forecast([10, 10], [10, 10], 10)
    assert score["step_directional_accuracy"] is None


def test_extreme_finite_prices_do_not_overflow_log_return_metrics():
    score = score_forecast([1e308], [1e308], 1e-308)

    assert score["mean_abs_cumulative_log_return_error"] == pytest.approx(0.0)
    assert score["close_level_ape"] == pytest.approx(0.0)
    assert score["forecast_drift_bias"] == pytest.approx(2 * math.log(1e308))
    assert score["realized_variance_absolute_error"] == pytest.approx(0.0)
    assert all(math.isfinite(value) for value in score.values() if value is not None)


def test_unrepresentable_close_level_error_raises_instead_of_returning_infinity():
    with pytest.raises(ValueError, match="close-level APE exceeds"):
        score_forecast([1e-308], [1e308], 1.0)


def test_drift_forecast_raises_when_extrapolation_exceeds_float_range():
    with pytest.raises(ValueError, match="outside the finite positive float range"):
        drift_forecast([1e-308, 1e308], 2)


def test_drift_forecast_handles_extreme_reversals_without_ratio_overflow():
    assert drift_forecast([1e308, 1e-308, 1e308], 1) == pytest.approx([1e308])
