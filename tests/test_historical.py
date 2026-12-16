import csv
from datetime import date, timedelta

import pytest

from kronos_lab.data import Candle
from kronos_lab.historical import _quarterly_origins, _window, quarter_starts, run_historical
from kronos_lab.historical_report import render_historical_report
from kronos_lab.metrics import moving_block_bootstrap_interval
from kronos_lab.real_data import DailySeries, load_daily_panel


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        writer.writerows(rows)


def prices(start, count, offset=0):
    rows = []
    for index in range(count):
        day = start + timedelta(days=index + offset)
        close = 100 + index + offset
        rows.append([day.isoformat(), close, close + 1, close - 1, close, 0])
    return rows


def test_loader_intersects_dates_and_excludes_vix(tmp_path):
    write_csv(tmp_path / "AAA.csv", prices(date(2020, 1, 1), 8))
    write_csv(tmp_path / "BBB.csv", prices(date(2020, 1, 2), 8, 1))
    write_csv(tmp_path / "VIX.csv", prices(date(2020, 1, 1), 8))
    panel = load_daily_panel(tmp_path)
    assert set(panel) == {"AAA", "BBB"}
    assert len(panel["AAA"].dates) == 6
    assert panel["AAA"].dates == panel["BBB"].dates


def test_loader_accepts_uppercase_csv_extension(tmp_path):
    write_csv(tmp_path / "AAA.CSV", prices(date(2020, 1, 1), 3))
    assert set(load_daily_panel(tmp_path)) == {"AAA"}


@pytest.mark.parametrize("row", [
    ["2020-01-01", 0, 2, 0, 1, 1],
    ["2020-01-01", 1, 2, 0.5, 1, -1],
    ["2020-01-01", 1, 0.9, 0.5, 1, 1],
])
def test_loader_rejects_invalid_market_rows(tmp_path, row):
    write_csv(tmp_path / "AAA.csv", [row, ["2020-01-02", 1, 2, 0.5, 1, 1]])
    with pytest.raises(ValueError):
        load_daily_panel(tmp_path)


def test_loader_rejects_out_of_order_dates(tmp_path):
    write_csv(tmp_path / "AAA.csv", [*prices(date(2020, 1, 1), 1), *prices(date(2019, 1, 1), 1)])
    with pytest.raises(ValueError, match="out-of-order"):
        load_daily_panel(tmp_path)


def make_series(ticker="AAA"):
    dates = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(1000))
    candles = tuple(Candle(i, 100 + i, 101 + i, 99 + i, 100 + i, 0) for i in range(1000))
    return DailySeries(ticker, dates, candles, __import__("pathlib").Path(__file__))


def test_quarter_origins_and_window_are_strictly_forward():
    assert quarter_starts(date(2020, 2, 10), date(2020, 8, 1)) == [date(2020, 4, 1), date(2020, 7, 1)]
    series = make_series()
    origin, context_start, target_end = _window(series, date(2020, 4, 1), 90, 10)
    assert series.dates[origin] >= date(2020, 4, 1)
    assert origin - context_start + 1 == 90
    assert target_end - (origin + 1) == 10
    assert context_start <= origin < origin + 1 < target_end
    assert _quarterly_origins(series, date(2020, 4, 1), date(2020, 4, 30)) == [date(2020, 4, 1)]


def test_forecaster_receives_context_and_not_future_values():
    series = make_series()
    observed = []

    def forecaster(context, **kwargs):
        observed.append((len(context), kwargs["x_timestamps"], kwargs["y_timestamps"]))
        return [context[-1].close] * kwargs["horizon"]

    run_historical({"AAA": series}, forecaster=forecaster,
                   start=date(2020, 4, 1), end=date(2020, 4, 30),
                   context_length=90, horizon=10, replicates=100)
    assert len(observed) == 1
    context_size, x_times, y_times = observed[0]
    assert context_size == 90
    assert len(x_times) == 90 and len(y_times) == 10
    assert x_times[-1] < y_times[0]


def test_model_failure_does_not_remove_baselines():
    def failing(*args, **kwargs):
        raise RuntimeError("expected synthetic failure")

    result = run_historical({"AAA": make_series()}, forecaster=failing,
                            start=date(2020, 4, 1), end=date(2020, 4, 30),
                            context_length=90, horizon=10, replicates=100)
    assert result["model_status"] == "partial"
    assert result["metrics"]["zero_return"]["overall"]["mean_abs_cumulative_log_return_error"]["mean"] is not None
    assert result["model"]["forecast_failure_count"] == 1
    assert result["volatility_proxy"]["kronos_forecast_failure_count"] == 1


def test_report_shows_primary_result_ticker_quarter_and_limits():
    result = run_historical({"AAA": make_series()}, start=date(2020, 4, 1),
                            end=date(2020, 4, 30), context_length=90,
                            horizon=10, replicates=100)
    report = render_historical_report(result)
    assert "Walk-forward forecast timeline" in report
    assert "Per-ticker results" in report and "Per-quarter results" in report
    assert "pretraining overlap is unknown" in report
    assert "One-session volatility-proxy result" in report
    assert "No investment recommendation" in report


def test_moving_block_interval_is_deterministic_and_checks_inputs():
    result = moving_block_bootstrap_interval(
        [0.1, -0.2, 0.3, 0.0, 0.1], seed=4, replicates=500, block_length=2
    )
    assert result == moving_block_bootstrap_interval(
        [0.1, -0.2, 0.3, 0.0, 0.1], seed=4, replicates=500, block_length=2
    )
    with pytest.raises(ValueError):
        moving_block_bootstrap_interval([1.0], seed=4, replicates=99, block_length=2)
