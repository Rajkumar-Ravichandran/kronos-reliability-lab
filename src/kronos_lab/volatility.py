"""One-step absolute-return volatility-proxy evaluation on historical close data."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date

from .real_data import DailySeries

VOLATILITY_PROTOCOL = {
    "target": "absolute close-to-close simple return",
    "horizon_sessions": 1,
    "feature_windows_sessions": [1, 5, 22],
    "har_training_window_sessions": 252,
    "primary_metric": "mae_absolute_return",
    "secondary_metrics": ["rmse_absolute_return", "qlike_squared_proxy"],
    "qlike_epsilon": 1e-12,
}


def absolute_returns(series: DailySeries) -> list[float]:
    values = [
        abs(series.candles[index].close / series.candles[index - 1].close - 1.0)
        for index in range(1, len(series.candles))
    ]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{series.ticker}: derived returns must be finite")
    if not all(math.isfinite(value * value) for value in values):
        raise ValueError(f"{series.ticker}: squared return proxies must be finite")
    return values


def _features(returns: list[float], target_index: int) -> tuple[float, float, float]:
    """Build lagged daily, weekly-mean, and monthly-mean features for a target index."""
    end = target_index - 1
    if end < 21:
        raise ValueError("at least 22 prior daily returns are required")
    return (
        returns[end],
        sum(returns[end - 4 : end + 1]) / 5,
        sum(returns[end - 21 : end + 1]) / 22,
    )


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve a small dense system with partial pivoting."""
    size = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        scale = max(abs(value) for row in augmented for value in row[:-1])
        if abs(augmented[pivot][column]) <= max(scale, 1.0) * 1e-12:
            raise ArithmeticError("HAR regression design is rank deficient")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [row[-1] for row in augmented]


def _ols_predict(features: list[tuple[float, float, float]], targets: list[float], current_row):
    if len(features) != len(targets) or len(features) < 5:
        raise ValueError("HAR regression requires at least five aligned training rows")
    means = [sum(x[column] for x in features) / len(features) for column in range(3)]
    scales = [
        math.sqrt(sum((x[column] - means[column]) ** 2 for x in features) / len(features))
        for column in range(3)
    ]
    if any(scale <= 1e-15 for scale in scales):
        raise ArithmeticError("HAR regression feature has no variation")
    design = [[1.0, *[(x[column] - means[column]) / scales[column] for column in range(3)]] for x in features]
    gram = [[sum(row[i] * row[j] for row in design) for j in range(4)] for i in range(4)]
    rhs = [sum(row[i] * target for row, target in zip(design, targets)) for i in range(4)]
    coefficients = _solve(gram, rhs)
    normalized = [(value - means[column]) / scales[column] for column, value in enumerate(current_row)]
    return coefficients[0] + sum(coefficients[column + 1] * normalized[column] for column in range(3))


def _har_forecast(returns: list[float], origin_return_index: int, training_window: int) -> tuple[float, str]:
    target_index = origin_return_index + 1
    current_features = _features(returns, target_index)
    first_target = max(22, target_index - training_window)
    training_targets = list(range(first_target, target_index))
    feature_rows = [_features(returns, index) for index in training_targets]
    target_values = [returns[index] for index in training_targets]
    try:
        prediction = _ols_predict(feature_rows, target_values, current_features)
    except ArithmeticError:
        return returns[origin_return_index], "persistence_fallback_rank_deficient"
    if not math.isfinite(prediction):
        return returns[origin_return_index], "persistence_fallback_nonfinite_fit"
    return max(0.0, prediction), "ols"


def _scores(actual: float, predicted: float) -> dict[str, float]:
    if not math.isfinite(actual) or not math.isfinite(predicted) or actual < 0 or predicted < 0:
        raise ValueError("volatility proxy values must be finite and nonnegative")
    squared_error = (actual - predicted) ** 2
    if not math.isfinite(squared_error):
        raise ValueError("volatility proxy squared error must be finite")
    epsilon = VOLATILITY_PROTOCOL["qlike_epsilon"]
    actual_variance = max(actual * actual, epsilon)
    predicted_variance = max(predicted * predicted, epsilon)
    log_ratio = math.log(actual_variance) - math.log(predicted_variance)
    if log_ratio > math.log(float.fromhex("0x1.fffffffffffffp+1023")):
        raise ValueError("QLIKE value is outside the finite numeric range")
    ratio = math.exp(log_ratio)
    return {
        "mae_absolute_return": abs(actual - predicted),
        "squared_error_absolute_return": squared_error,
        "qlike_squared_proxy": ratio - log_ratio - 1.0,
    }


def evaluate_volatility(
    panel: dict[str, DailySeries],
    model_cases: list[dict],
    *,
    start: date,
    end: date,
    training_window: int = 252,
) -> dict:
    """Score lagged baselines and first-step Kronos forecasts at shared quarterly origins."""
    if type(training_window) is not int or training_window < 5:
        raise ValueError("training_window must be at least five sessions")
    model_by_key = {}
    for case in model_cases:
        if case.get("status") != "complete":
            continue
        key = (case.get("ticker"), case.get("origin_date"))
        if key in model_by_key:
            raise ValueError(
                "duplicate completed model forecast for ticker and origin date: "
                f"{key[0]} {key[1]}"
            )
        model_by_key[key] = case
    model_failures_by_key = {
        (case.get("ticker"), case.get("quarter"))
        for case in model_cases
        if case.get("status") == "failed"
    }
    cases = []
    for ticker, series in sorted(panel.items()):
        returns = absolute_returns(series)
        first_by_quarter = {}
        for index, day in enumerate(series.dates[:-1]):
            if start <= day <= end:
                first_by_quarter.setdefault((day.year, (day.month - 1) // 3), (index, day))
        for index, day in first_by_quarter.values():
            actual_index = index
            if actual_index < 22:
                continue
            actual = returns[actual_index]
            trailing = returns[max(0, actual_index - 22) : actual_index]
            mean_22 = sum(trailing) / len(trailing)
            feature_status = "ols"
            try:
                har, feature_status = _har_forecast(returns, actual_index - 1, training_window)
            except ValueError:
                har = mean_22
                feature_status = "rolling_mean_fallback_insufficient_history"
            forecasts = {
                "rolling_mean_22": mean_22,
                "persistence": returns[actual_index - 1],
                "har_abs_return": har,
            }
            model_forecast_status = "not_run"
            model_case = model_by_key.get((ticker, day.isoformat()))
            if model_case:
                model_forecast_status = "invalid_output"
                last_close = series.candles[index].close
                model_prices = model_case.get("predicted_close", [])
                if model_prices:
                    predicted_close = model_prices[0]
                    if math.isfinite(predicted_close) and predicted_close > 0:
                        model_return = abs(predicted_close / last_close - 1.0)
                        if math.isfinite(model_return):
                            forecasts["kronos_close_derived"] = model_return
                            model_forecast_status = "complete"
            quarter = f"{day.year}-Q{(day.month - 1) // 3 + 1}"
            if model_forecast_status == "not_run" and (ticker, quarter) in model_failures_by_key:
                model_forecast_status = "failed"
            cases.append({
                "ticker": ticker,
                "quarter": quarter,
                "origin_date": day.isoformat(),
                "target_date": series.dates[index + 1].isoformat(),
                "target_absolute_return": actual,
                "har_fit_status": feature_status,
                "kronos_forecast_status": model_forecast_status,
                "scores": {name: _scores(actual, prediction) for name, prediction in forecasts.items()},
            })

    model_names = sorted({name for case in cases for name in case["scores"]})
    summaries = {}
    for model in model_names:
        model_rows = [case for case in cases if model in case["scores"]]
        metric_names = ("mae_absolute_return", "rmse_absolute_return", "qlike_squared_proxy")
        summaries[model] = {"n_asset_quarters": len(model_rows), "by_quarter": {}}
        for quarter in sorted({case["quarter"] for case in model_rows}):
            rows = [case for case in model_rows if case["quarter"] == quarter]
            summaries[model]["by_quarter"][quarter] = {
                "mae_absolute_return": sum(
                    case["scores"][model]["mae_absolute_return"] for case in rows
                ) / len(rows),
                "rmse_absolute_return": math.sqrt(sum(
                    case["scores"][model]["squared_error_absolute_return"] for case in rows
                ) / len(rows)),
                "qlike_squared_proxy": sum(
                    case["scores"][model]["qlike_squared_proxy"] for case in rows
                ) / len(rows),
            }
        summaries[model]["overall"] = {
            metric: sum(values[metric] for values in summaries[model]["by_quarter"].values())
            / len(summaries[model]["by_quarter"])
            if summaries[model]["by_quarter"] else None
            for metric in metric_names
        }
    protocol = {
        **VOLATILITY_PROTOCOL,
        "har_training_window_sessions": training_window,
    }
    return {
        "protocol": protocol,
        "protocol_sha256": hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "primary_metric": "mae_absolute_return",
        "summaries": summaries,
        "case_count": len(cases),
        "har_fallback_count": sum(case["har_fit_status"] != "ols" for case in cases),
        "kronos_forecast_success_count": sum(
            "kronos_close_derived" in case["scores"] for case in cases
        ),
        "kronos_forecast_failure_count": sum(
            case["kronos_forecast_status"] == "failed" for case in cases
        ),
        "kronos_invalid_output_count": sum(
            case["kronos_forecast_status"] == "invalid_output" for case in cases
        ),
        "kronos_not_run_count": sum(
            case["kronos_forecast_status"] == "not_run" for case in cases
        ),
        "cases": cases,
        "limitations": [
            "Absolute close-to-close return is a daily volatility proxy, not intraday realized volatility.",
            "Quarterly origins and the fixed selected-equity panel limit generalization.",
            "Close-derived model volatility comes from one Kronos forecast path and is not a calibrated distribution.",
            "QLIKE uses squared absolute-return proxies with a fixed numerical epsilon.",
        ],
    }
