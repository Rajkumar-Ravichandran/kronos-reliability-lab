"""Leakage-safe forecasts and path-level forecast metrics."""
from __future__ import annotations
import math
import random


def zero_return(context: list[float], horizon: int) -> list[float]:
    _validate(context, horizon)
    return [context[-1]] * horizon


def drift_forecast(context: list[float], horizon: int) -> list[float]:
    _validate(context, horizon)
    mean_return = sum(math.log(b / a) for a, b in zip(context, context[1:])) / max(1, len(context) - 1)
    return [context[-1] * math.exp(mean_return * step) for step in range(1, horizon + 1)]


def _validate(context: list[float], horizon: int) -> None:
    if len(context) < 2 or horizon < 1 or any(not math.isfinite(x) or x <= 0 for x in context):
        raise ValueError("context needs two positive finite prices and horizon must be positive")


def score_forecast(actual: list[float], predicted: list[float], last_close: float) -> dict[str, float]:
    if not actual or len(actual) != len(predicted) or last_close <= 0:
        raise ValueError("actual and predicted must have equal nonzero lengths")
    if any(x <= 0 or not math.isfinite(x) for x in actual + predicted):
        raise ValueError("prices must be positive and finite")
    errors = [abs(math.log(a / last_close) - math.log(p / last_close)) for a, p in zip(actual, predicted)]
    actual_moves = [math.log(a / last_close) for a in actual]
    predicted_moves = [math.log(p / last_close) for p in predicted]
    direction = sum((a >= 0) == (p >= 0) for a, p in zip(actual_moves, predicted_moves)) / len(actual)
    return {
        "mean_abs_log_return_error": sum(errors) / len(errors),
        "close_level_ape": sum(abs(a - p) / a for a, p in zip(actual, predicted)) / len(actual),
        "directional_accuracy": direction,
        "forecast_drift_bias": sum(predicted_moves) / len(predicted_moves),
    }


def paired_bootstrap(values: list[float], *, seed: int = 0, replicates: int = 2000) -> dict[str, float]:
    if not values or replicates < 100 or any(not math.isfinite(x) for x in values):
        raise ValueError("values must be finite and non-empty, with at least 100 replicates")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(replicates))
    return {"mean": sum(values) / n, "low_95": means[int(0.025 * replicates)], "high_95": means[min(replicates - 1, int(0.975 * replicates))]}
