"""Deterministic synthetic benchmark with independent paths as sampling units."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
import random
from .data import Scenario, generate_path, transform_prices
from .metrics import drift_forecast, paired_bootstrap, score_forecast, zero_return

SCENARIOS = [
    Scenario("zero_drift", drift=0.0),
    Scenario("positive_drift", drift=0.001),
    Scenario("negative_drift", drift=-0.001),
    Scenario("volatility_shift", volatility_change_at=90, volatility_after=0.03),
    Scenario("heavy_tail", heavy_tail=True),
]


def protocol_hash() -> str:
    protocol = {"scenarios": [asdict(s) for s in SCENARIOS], "length": 160, "context": 96, "horizon": 16, "paths_per_scenario": 20, "seed": 20261216}
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def run_benchmark() -> dict:
    path_scores: dict[str, dict[str, list[float]]] = {}
    scale_sensitivity: list[float] = []
    translation_sensitivity: list[float] = []
    n_paths = 20
    for s_idx, scenario in enumerate(SCENARIOS):
        for i in range(n_paths):
            seed = 20261216 + s_idx * 10000 + i
            candles = generate_path(scenario, seed=seed, length=160)
            closes = [c.close for c in candles]
            context, actual = closes[48:144], closes[144:160]
            forecasts = {
                "zero_return": zero_return(context, len(actual)),
                "context_drift": drift_forecast(context, len(actual)),
            }
            for name, pred in forecasts.items():
                score = score_forecast(actual, pred, context[-1])
                path_scores.setdefault(name, {}).setdefault(scenario.name, []).append(score["mean_abs_log_return_error"])
            shifted = transform_prices(candles, scale=1.0, shift=75.0)
            scaled = transform_prices(candles, scale=3.0)
            scaled = transform_prices(candles, scale=3.0)
            shifted_context = [c.close for c in shifted[48:144]]
            shifted_pred = drift_forecast(shifted_context, len(actual))
            original_returns = [p / context[-1] for p in forecasts["context_drift"]]
            shifted_returns = [p / shifted_context[-1] for p in shifted_pred]
            scaled_context = [c.close for c in scaled[48:144]]
            scaled_pred = drift_forecast(scaled_context, len(actual))
            scaled_returns = [p / scaled_context[-1] for p in scaled_pred]
            scale_sensitivity.extend(abs(a - b) for a, b in zip(original_returns, scaled_returns))
            translation_sensitivity.extend(abs(a - b) for a, b in zip(original_returns, shifted_returns))
    summary = {}
    for model, scenarios in path_scores.items():
        summary[model] = {}
        for scenario, errors in scenarios.items():
            summary[model][scenario] = {"n_paths": len(errors), "mae_log_return": paired_bootstrap(errors)}
    paired_differences = {}
    for scenario in [item.name for item in SCENARIOS]:
        zero_errors = path_scores["zero_return"][scenario]
        drift_errors = path_scores["context_drift"][scenario]
        paired_differences[scenario] = {"drift_minus_zero_mae_log_return": paired_bootstrap([d - z for z, d in zip(zero_errors, drift_errors)])}
    return {
        "title": "Kronos Reliability Lab synthetic controls",
        "protocol_sha256": protocol_hash(),
        "seed": 20261216,
        "model_status": "not_run",
        "note": "Synthetic diagnostic only. No market or profitability claim.",
        "metrics": summary,
        "paired_comparisons": paired_differences,
        "metamorphic": {"scale_return_ratio_max_abs_diff": max(scale_sensitivity), "scale_return_ratio_median_abs_diff": sorted(scale_sensitivity)[len(scale_sensitivity)//2], "translation_return_ratio_max_abs_diff": max(translation_sensitivity), "translation_return_ratio_median_abs_diff": sorted(translation_sensitivity)[len(translation_sensitivity)//2]},
    }
