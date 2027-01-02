from datetime import date, timedelta

import pytest

from kronos_lab.data import Candle
from kronos_lab.real_data import DailySeries
from kronos_lab.volatility import (
    _features,
    _har_forecast,
    _scores,
    absolute_returns,
    evaluate_volatility,
)


def make_series():
    dates = tuple(date(2020, 1, 1) + timedelta(days=index) for index in range(500))
    closes = [100.0]
    for index in range(1, len(dates)):
        closes.append(closes[-1] * (1 + ((index * 37) % 101 - 50) / 10000))
    candles = tuple(
        Candle(index, close, close * 1.01, close * 0.99, close, 0)
        for index, close in enumerate(closes)
    )
    return DailySeries("AAA", dates, candles, __import__("pathlib").Path("AAA.csv"))


def test_feature_windows_use_only_returns_before_target():
    values = [float(index) for index in range(30)]
    assert _features(values, 22) == (21.0, 19.0, 10.5)
    assert _features(values, 22) == _features(values[:22] + [999.0] * 8, 22)


def test_har_forecast_is_unchanged_by_values_after_forecast_origin():
    values = [0.01 + ((index * 37) % 97) / 10000 for index in range(400)]
    expected, status = _har_forecast(values, 300, 252)
    changed_future = values[:302] + [9.0] * (len(values) - 302)
    actual, changed_status = _har_forecast(changed_future, 300, 252)
    assert status == changed_status == "ols"
    assert actual == expected


def test_absolute_returns_and_proxy_scores_are_well_defined():
    series = make_series()
    returns = absolute_returns(series)
    assert len(returns) == len(series.dates) - 1
    assert returns[0] == abs(series.candles[1].close / series.candles[0].close - 1)
    score = _scores(0.02, 0.01)
    assert score["mae_absolute_return"] == 0.01
    assert score["squared_error_absolute_return"] == 0.0001
    assert score["qlike_squared_proxy"] > 0


def test_quarterly_volatility_cases_are_lagged_and_include_kronos_first_step():
    series = make_series()
    origin = date(2020, 4, 1)
    origin_index = series.dates.index(origin)
    result = evaluate_volatility(
        {"AAA": series},
        [{
            "ticker": "AAA",
            "origin_date": origin.isoformat(),
            "status": "complete",
            "predicted_close": [series.candles[origin_index].close * 1.01],
        }],
        start=origin,
        end=origin,
    )
    assert result["case_count"] == 1
    case = result["cases"][0]
    assert case["target_date"] == series.dates[origin_index + 1].isoformat()
    assert case["target_absolute_return"] == absolute_returns(series)[origin_index]
    assert "kronos_close_derived" in case["scores"]
    assert "har_abs_return" in case["scores"]
    assert result["primary_metric"] == "mae_absolute_return"
    assert result["kronos_forecast_success_count"] == 1
    assert case["kronos_forecast_status"] == "complete"


def test_custom_har_training_window_updates_the_single_protocol_field():
    series = make_series()
    origin = date(2020, 4, 1)
    short = evaluate_volatility({"AAA": series}, [], start=origin, end=origin, training_window=25)
    long = evaluate_volatility({"AAA": series}, [], start=origin, end=origin, training_window=35)

    assert short["protocol"]["har_training_window_sessions"] == 25
    assert long["protocol"]["har_training_window_sessions"] == 35
    assert "training_window_sessions" not in short["protocol"]
    assert short["protocol_sha256"] != long["protocol_sha256"]


@pytest.mark.parametrize("training_window", [True, 4, 5.5, "10"])
def test_training_window_rejects_non_integer_or_too_small_values(training_window):
    with pytest.raises(ValueError, match="training_window must be at least five sessions"):
        evaluate_volatility(
            {"AAA": make_series()},
            [],
            start=date(2020, 4, 1),
            end=date(2020, 4, 1),
            training_window=training_window,
        )


def test_duplicate_completed_model_forecasts_for_origin_are_rejected():
    series = make_series()
    origin = date(2020, 4, 1)
    origin_index = series.dates.index(origin)
    model_case = {
        "ticker": "AAA",
        "origin_date": origin.isoformat(),
        "status": "complete",
        "predicted_close": [series.candles[origin_index].close * 1.01],
    }

    with pytest.raises(ValueError, match="duplicate completed model forecast"):
        evaluate_volatility(
            {"AAA": series},
            [model_case, {**model_case, "predicted_close": [model_case["predicted_close"][0] * 2]}],
            start=origin,
            end=origin,
        )
