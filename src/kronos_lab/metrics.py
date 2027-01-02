"""Leakage-safe forecasts and independent-path bootstrap metrics."""
from __future__ import annotations

import math
import random
import sys


def zero_return(context: list[float], horizon: int) -> list[float]:
    _validate(context, horizon)
    return [context[-1]] * horizon


def drift_forecast(context: list[float], horizon: int) -> list[float]:
    _validate(context, horizon)
    log_prices = [math.log(price) for price in context]
    mean_return = (log_prices[-1] - log_prices[0]) / (len(context) - 1)
    minimum_log = math.log(math.ulp(0.0))
    maximum_log = math.log(sys.float_info.max)
    forecasts = []
    for step in range(1, horizon + 1):
        log_forecast = log_prices[-1] + mean_return * step
        if not minimum_log <= log_forecast <= maximum_log:
            raise ValueError("drift forecast is outside the finite positive float range")
        forecasts.append(math.exp(log_forecast))
    return forecasts


def _validate(context: list[float], horizon: int) -> None:
    if (
        len(context) < 2
        or not isinstance(horizon, int)
        or isinstance(horizon, bool)
        or horizon < 1
        or any(not math.isfinite(x) or x <= 0 for x in context)
    ):
        raise ValueError("context needs two positive finite prices and horizon must be a positive integer")


def score_forecast(actual: list[float], predicted: list[float], last_close: float) -> dict[str, float | None]:
    if not actual or len(actual) != len(predicted) or not math.isfinite(last_close) or last_close <= 0:
        raise ValueError("actual and predicted need equal nonzero lengths and last_close must be positive finite")
    if any(x <= 0 or not math.isfinite(x) for x in actual + predicted):
        raise ValueError("prices must be positive and finite")

    log_last_close = math.log(last_close)
    actual_cumulative = [math.log(value) - log_last_close for value in actual]
    predicted_cumulative = [math.log(value) - log_last_close for value in predicted]
    actual_steps = [
        math.log(b) - math.log(a) for a, b in zip([last_close, *actual[:-1]], actual)
    ]
    predicted_steps = [
        math.log(b) - math.log(a) for a, b in zip([last_close, *predicted[:-1]], predicted)
    ]
    actual_realized_variance = sum(value * value for value in actual_steps)
    predicted_realized_variance = sum(value * value for value in predicted_steps)
    directional_samples = [(a, p) for a, p in zip(actual_steps, predicted_steps) if abs(a) > 1e-12]
    direction = (
        sum(abs(p) > 1e-12 and (a > 0) == (p > 0) for a, p in directional_samples)
        / len(directional_samples)
        if directional_samples
        else None
    )
    close_level_apes = []
    max_log_ratio = math.log(sys.float_info.max)
    for observed, forecast in zip(actual, predicted):
        log_ratio = math.log(forecast) - math.log(observed)
        if log_ratio > max_log_ratio:
            raise ValueError("close-level APE exceeds the finite numeric range")
        close_level_apes.append(abs(math.expm1(log_ratio)))
    result = {
        "mean_abs_cumulative_log_return_error": sum(
            abs(a - p) for a, p in zip(actual_cumulative, predicted_cumulative)
        ) / len(actual),
        "close_level_ape": sum(value / len(close_level_apes) for value in close_level_apes),
        "step_directional_accuracy": direction,
        "forecast_drift_bias": sum(predicted_cumulative) / len(predicted_cumulative),
        "realized_variance_absolute_error": abs(
            actual_realized_variance - predicted_realized_variance
        ),
    }
    if not all(math.isfinite(value) for value in result.values() if value is not None):
        raise ValueError("forecast metrics exceed the finite numeric range")
    return result


def score_quantile_forecast(
    actual: list[float],
    quantiles: dict[str, list[float]],
    last_close: float,
) -> dict[str, float | int | dict[str, float]]:
    """Score q10/q50/q90 forecasts on cumulative log returns for one path."""
    levels = ("0.1", "0.5", "0.9")
    if (
        not actual
        or any(level not in quantiles for level in levels)
        or any(len(quantiles[level]) != len(actual) for level in levels)
        or not math.isfinite(last_close)
        or last_close <= 0
    ):
        raise ValueError("quantile forecasts must include equal-length q10, q50, and q90 values")
    if any(
        not math.isfinite(value) or value <= 0
        for values in (actual, *(quantiles[level] for level in levels))
        for value in values
    ):
        raise ValueError("actual and quantile close prices must be positive and finite")

    origin = math.log(last_close)
    observed = [math.log(value) - origin for value in actual]
    predicted = {
        level: [math.log(value) - origin for value in quantiles[level]] for level in levels
    }
    pinball = {}
    for level in levels:
        q = float(level)
        errors = [y - forecast for y, forecast in zip(observed, predicted[level])]
        pinball[level] = sum(max(q * error, (q - 1) * error) for error in errors) / len(errors)

    lower = predicted["0.1"]
    upper = predicted["0.9"]
    return {
        "pinball_loss": pinball,
        "coverage_80": sum(lo <= y <= hi for lo, y, hi in zip(lower, observed, upper))
        / len(observed),
        "interval_width_80": sum(hi - lo for lo, hi in zip(lower, upper)) / len(observed),
        "quantile_crossings": sum(
            lo > med or med > hi
            for lo, med, hi in zip(lower, predicted["0.5"], upper)
        ),
        "forecast_points": len(observed),
    }


def path_bootstrap_interval(
    path_level_values: list[float], *, seed: int, replicates: int
) -> dict[str, float]:
    """Bootstrap path-level scores or paired differences by resampling paths with replacement."""
    if (
        not path_level_values
        or not isinstance(replicates, int)
        or isinstance(replicates, bool)
        or replicates < 100
        or any(not math.isfinite(x) for x in path_level_values)
    ):
        raise ValueError("values must be finite and non-empty, with at least 100 integer replicates")
    rng = random.Random(seed)
    n = len(path_level_values)
    means = sorted(
        sum(path_level_values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(replicates)
    )
    return {
        "mean": sum(path_level_values) / n,
        "low_95": means[int(0.025 * replicates)],
        "high_95": means[min(replicates - 1, int(0.975 * replicates))],
    }


def moving_block_bootstrap_interval(
    values: list[float], *, seed: int, replicates: int, block_length: int
) -> dict[str, float]:
    """Bootstrap a chronological series with circular contiguous blocks."""
    if (
        not values
        or not isinstance(replicates, int)
        or isinstance(replicates, bool)
        or replicates < 100
        or not isinstance(block_length, int)
        or isinstance(block_length, bool)
        or not 1 <= block_length <= len(values)
        or any(not math.isfinite(value) for value in values)
    ):
        raise ValueError("values must be finite and block/replicate counts must be valid")
    rng = random.Random(seed)
    n = len(values)
    blocks_needed = math.ceil(n / block_length)
    means = []
    for _ in range(replicates):
        sample = []
        for _ in range(blocks_needed):
            start = rng.randrange(n)
            sample.extend(values[(start + offset) % n] for offset in range(block_length))
        means.append(sum(sample[:n]) / n)
    means.sort()
    return {
        "mean": sum(values) / n,
        "low_95": means[int(0.025 * replicates)],
        "high_95": means[min(replicates - 1, int(0.975 * replicates))],
    }
