"""Deterministic synthetic benchmark with independent paths as sampling units."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

from .data import Scenario, generate_path, transform_prices
from .metrics import (
    drift_forecast,
    path_bootstrap_interval,
    score_forecast,
    score_quantile_forecast,
    zero_return,
)

BASE_SEED = 20261216
BOOTSTRAP_SEED = 99173
BOOTSTRAP_REPLICATES = 2000
PATHS_PER_SCENARIO = 20
METAMORPHIC_PATHS_PER_SCENARIO = 5
CONTEXT_START = 48
CONTEXT_END = 144
HORIZON = 16

SCENARIOS = [
    Scenario("zero_drift", drift=0.0),
    Scenario("positive_drift", drift=0.001),
    Scenario("negative_drift", drift=-0.001),
    Scenario("volatility_shift_observed", volatility_change_at=90, volatility_after=0.03),
    Scenario("volatility_shift_unseen", volatility_change_at=144, volatility_after=0.03),
    Scenario("student_t_df3", shock_distribution="student_t_df3"),
]

# Group the frozen scenarios into interpretable stress families. These groups
# reuse the same independent paths and are descriptive, not new market regimes.
SCENARIO_FAMILIES = {
    "drift": ("zero_drift", "positive_drift", "negative_drift"),
    "volatility_shift": ("volatility_shift_observed", "volatility_shift_unseen"),
    "heavy_tails": ("student_t_df3",),
}


def protocol_hash() -> str:
    protocol = {
        "scenarios": [asdict(s) for s in SCENARIOS],
        "scenario_families": SCENARIO_FAMILIES,
        "path_length": 160,
        "context_start": CONTEXT_START,
        "context_end": CONTEXT_END,
        "horizon": HORIZON,
        "paths_per_scenario": PATHS_PER_SCENARIO,
        "seed": BASE_SEED,
        "timestamp_start": "2025-01-01T00:00:00",
        "forecast_temperature": 0.6,
        "top_p": 0.9,
        "sample_count": 10,
        "metamorphic_paths_per_scenario": METAMORPHIC_PATHS_PER_SCENARIO,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "secondary_metric": "absolute error in horizon realized variance from close-to-close log returns",
        "probabilistic_metrics": {
            "levels": [0.1, 0.5, 0.9],
            "score_scale": "cumulative log return from the forecast origin",
            "pinball_loss": "mean per-step quantile loss, summarized per independent path",
            "interval_coverage": "observed values between q0.1 and q0.9, nominal coverage 0.8",
            "interval_width": "mean q0.9 minus q0.1 cumulative log-return range",
            "bootstrap_unit": "independent path",
        },
    }
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def run_benchmark(forecaster=None) -> dict:
    model_key = getattr(forecaster, "model_key", "kronos") if forecaster is not None else "kronos"
    scores: dict[str, dict[str, dict[int, dict]]] = {}
    path_results: dict[str, dict[str, list[dict]]] = {}
    distribution_scores: dict[str, dict[int, dict]] = {}
    model_failures: list[dict] = []
    metamorphic_failures: list[dict] = []
    metamorphic_differences = {"scale": [], "translation": []}
    n_paths = PATHS_PER_SCENARIO

    def record_score(model: str, scenario: str, path_id: int, record: dict) -> None:
        scores.setdefault(model, {}).setdefault(scenario, {})[path_id] = record["score"]
        path_results.setdefault(model, {}).setdefault(scenario, []).append(record)

    for scenario_index, scenario in enumerate(SCENARIOS):
        for path_id in range(n_paths):
            seed = BASE_SEED + scenario_index * 10000 + path_id
            candles = generate_path(scenario, seed=seed, length=160)
            closes = [c.close for c in candles]
            context = closes[CONTEXT_START:CONTEXT_END]
            actual = closes[CONTEXT_END:CONTEXT_END + HORIZON]
            last_close = context[-1]
            forecasts = {
                "zero_return": zero_return(context, len(actual)),
                "context_drift": drift_forecast(context, len(actual)),
            }

            for name, predicted in forecasts.items():
                record_score(name, scenario.name, path_id, {
                    "path_id": path_id,
                    "seed": seed,
                    "last_close": last_close,
                    "actual_close": actual,
                    "predicted_close": predicted,
                    "score": score_forecast(actual, predicted, last_close),
                })

            if forecaster is None:
                continue

            try:
                forecast_args = {
                    "context_start": CONTEXT_START,
                    "context_end": CONTEXT_END,
                    "horizon": HORIZON,
                    "seed": seed,
                }
                distribution = None
                probabilistic_score = None
                distribution_method = getattr(forecaster, "predict_distribution", None)
                if callable(distribution_method):
                    distribution = distribution_method(candles, **forecast_args)
                    predicted = distribution["0.5"]
                    probabilistic_score = score_quantile_forecast(
                        actual, distribution, last_close
                    )
                else:
                    predicted = forecaster(candles, **forecast_args)
                model_score = score_forecast(actual, predicted, last_close)
            except Exception as exc:  # noqa: BLE001 - record one failed forecast and continue
                model_failures.append({
                    "scenario": scenario.name,
                    "path_id": path_id,
                    "stage": "forecast",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            path_record = {
                "path_id": path_id,
                "seed": seed,
                "last_close": last_close,
                "actual_close": actual,
                "predicted_close": predicted,
                "score": model_score,
            }
            if distribution is not None and probabilistic_score is not None:
                path_record["quantile_predictions"] = distribution
                path_record["probabilistic_score"] = probabilistic_score
                distribution_scores.setdefault(scenario.name, {})[path_id] = probabilistic_score
            record_score(model_key, scenario.name, path_id, path_record)

            if path_id < METAMORPHIC_PATHS_PER_SCENARIO:
                transformations = (
                    ("scale", transform_prices(candles, scale=3.0)),
                    ("translation", transform_prices(candles, shift=75.0)),
                )
                for name, transformed in transformations:
                    try:
                        altered = forecaster(
                            transformed,
                            context_start=CONTEXT_START,
                            context_end=CONTEXT_END,
                            horizon=HORIZON,
                            seed=seed,
                        )
                        if len(altered) != HORIZON:
                            raise ValueError(f"Expected {HORIZON} forecasts, received {len(altered)}")
                        base_ratio = [value / last_close for value in predicted]
                        altered_ratio = [value / transformed[CONTEXT_END - 1].close for value in altered]
                        metamorphic_differences[name].extend(
                            abs(a - b) for a, b in zip(base_ratio, altered_ratio)
                        )
                    except Exception as exc:  # noqa: BLE001 - record one failed forecast and continue
                        metamorphic_failures.append({
                            "scenario": scenario.name,
                            "path_id": path_id,
                            "stage": name,
                            "error": f"{type(exc).__name__}: {exc}",
                        })

    summary: dict[str, dict] = {}
    for model_index, (model, scenarios) in enumerate(scores.items()):
        summary[model] = {}
        for scenario_index, (scenario, path_scores) in enumerate(scenarios.items()):
            ordered_ids = sorted(path_scores)
            errors = [path_scores[i]["mean_abs_cumulative_log_return_error"] for i in ordered_ids]
            realized_variance_errors = [
                path_scores[i]["realized_variance_absolute_error"] for i in ordered_ids
            ]
            summary[model][scenario] = {
                "n_paths": len(errors),
                "mean_abs_cumulative_log_return_error": path_bootstrap_interval(
                    errors,
                    seed=BOOTSTRAP_SEED + model_index * 1000 + scenario_index,
                    replicates=BOOTSTRAP_REPLICATES,
                ),
                "realized_variance_absolute_error": path_bootstrap_interval(
                    realized_variance_errors,
                    seed=BOOTSTRAP_SEED + model_index * 1000 + scenario_index + 100,
                    replicates=BOOTSTRAP_REPLICATES,
                ),
            }
            path_distribution_scores = distribution_scores.get(scenario, {})
            common_distribution_ids = sorted(set(ordered_ids) & path_distribution_scores.keys())
            if model == model_key and common_distribution_ids:
                by_path = [path_distribution_scores[path_id] for path_id in common_distribution_ids]
                distribution_summary = {
                    "n_paths": len(by_path),
                    "nominal_coverage_80": 0.8,
                    "pinball_loss": {
                        level: path_bootstrap_interval(
                            [item["pinball_loss"][level] for item in by_path],
                            seed=BOOTSTRAP_SEED + model_index * 1000 + scenario_index + offset,
                            replicates=BOOTSTRAP_REPLICATES,
                        )
                        for offset, level in enumerate(("0.1", "0.5", "0.9"))
                    },
                    "coverage_80": path_bootstrap_interval(
                        [item["coverage_80"] for item in by_path],
                        seed=BOOTSTRAP_SEED + model_index * 1000 + scenario_index + 20,
                        replicates=BOOTSTRAP_REPLICATES,
                    ),
                    "interval_width_80": path_bootstrap_interval(
                        [item["interval_width_80"] for item in by_path],
                        seed=BOOTSTRAP_SEED + model_index * 1000 + scenario_index + 40,
                        replicates=BOOTSTRAP_REPLICATES,
                    ),
                    "quantile_crossing_count": sum(
                        item["quantile_crossings"] for item in by_path
                    ),
                    "forecast_points": sum(item["forecast_points"] for item in by_path),
                }
                summary[model][scenario]["probabilistic"] = distribution_summary

    paired_differences = {}
    paired_realized_variance_differences = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        scenario_scores = scores
        zero_by_id = scenario_scores["zero_return"][scenario.name]
        drift_by_id = scenario_scores["context_drift"][scenario.name]
        contrasts = {
            "context_drift_minus_zero_return": [
                drift_by_id[i]["mean_abs_cumulative_log_return_error"]
                - zero_by_id[i]["mean_abs_cumulative_log_return_error"]
                for i in sorted(zero_by_id.keys() & drift_by_id.keys())
            ]
        }
        if forecaster is not None and scenario.name in scenario_scores.get(model_key, {}):
            model_by_id = scenario_scores[model_key][scenario.name]
            common_ids = sorted(zero_by_id.keys() & drift_by_id.keys() & model_by_id.keys())
            contrasts[f"{model_key}_minus_zero_return"] = [
                model_by_id[i]["mean_abs_cumulative_log_return_error"]
                - zero_by_id[i]["mean_abs_cumulative_log_return_error"]
                for i in common_ids
            ]
            contrasts[f"{model_key}_minus_context_drift"] = [
                model_by_id[i]["mean_abs_cumulative_log_return_error"]
                - drift_by_id[i]["mean_abs_cumulative_log_return_error"]
                for i in common_ids
            ]
        paired_differences[scenario.name] = {
            name: path_bootstrap_interval(
                values,
                seed=BOOTSTRAP_SEED + scenario_index,
                replicates=BOOTSTRAP_REPLICATES,
            )
            for name, values in contrasts.items()
        }
        # Score dictionaries are keyed by path ID. Pair only paths shared by
        # each forecast before bootstrapping the secondary metric.
        zero_variance_scores = {
            path_id: record["realized_variance_absolute_error"]
            for path_id, record in scores["zero_return"][scenario.name].items()
        }
        drift_variance_scores = {
            path_id: record["realized_variance_absolute_error"]
            for path_id, record in scores["context_drift"][scenario.name].items()
        }
        common_variance_ids = sorted(zero_variance_scores.keys() & drift_variance_scores.keys())
        variance_contrasts = {
            "context_drift_minus_zero_return": [
                drift_variance_scores[path_id] - zero_variance_scores[path_id]
                for path_id in common_variance_ids
            ]
        }
        model_variance_scores = {
            path_id: record["realized_variance_absolute_error"]
            for path_id, record in scores.get(model_key, {}).get(scenario.name, {}).items()
        }
        common_variance_ids = sorted(
            set(common_variance_ids) & model_variance_scores.keys()
        )
        if common_variance_ids:
            variance_contrasts[f"{model_key}_minus_zero_return"] = [
                model_variance_scores[path_id] - zero_variance_scores[path_id]
                for path_id in common_variance_ids
            ]
            variance_contrasts[f"{model_key}_minus_context_drift"] = [
                model_variance_scores[path_id] - drift_variance_scores[path_id]
                for path_id in common_variance_ids
            ]
        paired_realized_variance_differences[scenario.name] = {
            name: path_bootstrap_interval(
                values,
                seed=BOOTSTRAP_SEED + scenario_index + 500,
                replicates=BOOTSTRAP_REPLICATES,
            )
            for name, values in variance_contrasts.items()
        }

    # Pool path-level paired differences within predeclared scenario families.
    # Paths remain the resampling unit. Scenario family membership is fixed in
    # the protocol and each path has a distinct deterministic seed.
    family_comparisons: dict[str, dict] = {}
    for family_index, (family, scenario_names) in enumerate(SCENARIO_FAMILIES.items()):
        comparisons: dict[str, list[float]] = {}
        for scenario_name in scenario_names:
            zero_by_id = scores["zero_return"].get(scenario_name, {})
            drift_by_id = scores["context_drift"].get(scenario_name, {})
            common_ids = sorted(zero_by_id.keys() & drift_by_id.keys())
            comparisons.setdefault("context_drift_minus_zero_return", []).extend(
                drift_by_id[path_id]["mean_abs_cumulative_log_return_error"]
                - zero_by_id[path_id]["mean_abs_cumulative_log_return_error"]
                for path_id in common_ids
            )
            model_by_id = scores.get(model_key, {}).get(scenario_name, {})
            model_ids = sorted(set(common_ids) & model_by_id.keys())
            if model_ids:
                comparisons.setdefault(f"{model_key}_minus_zero_return", []).extend(
                    model_by_id[path_id]["mean_abs_cumulative_log_return_error"]
                    - zero_by_id[path_id]["mean_abs_cumulative_log_return_error"]
                    for path_id in model_ids
                )
                comparisons.setdefault(f"{model_key}_minus_context_drift", []).extend(
                    model_by_id[path_id]["mean_abs_cumulative_log_return_error"]
                    - drift_by_id[path_id]["mean_abs_cumulative_log_return_error"]
                    for path_id in model_ids
                )
        family_comparisons[family] = {
            "scenario_names": list(scenario_names),
            "comparisons": {
                name: {
                    "n_paths": len(values),
                    **path_bootstrap_interval(
                        values,
                        seed=BOOTSTRAP_SEED + 2000 + family_index * 20 + comparison_index,
                        replicates=BOOTSTRAP_REPLICATES,
                    ),
                }
                for comparison_index, (name, values) in enumerate(comparisons.items())
                if values
            },
        }

    project_root = Path(__file__).resolve().parents[2]
    implementation_hash = hashlib.sha256()
    implementation_files = (
        "src/kronos_lab/benchmark.py",
        "src/kronos_lab/data.py",
        "src/kronos_lab/metrics.py",
        "src/kronos_lab/report.py",
        "src/kronos_lab/kronos_adapter.py",
        "src/kronos_lab/chronos3_adapter.py",
        "src/kronos_lab/cli.py",
        "pyproject.toml",
    )
    for relative_path in implementation_files:
        source_file = project_root / relative_path
        implementation_hash.update(relative_path.encode())
        implementation_hash.update(source_file.read_bytes())

    model_info = None
    if forecaster is not None:
        model_info = {
            "id": getattr(forecaster, "model_id", "unknown"),
            "revision": getattr(forecaster, "model_revision", "unknown"),
            "tokenizer_id": getattr(forecaster, "tokenizer_id", "not_applicable"),
            "tokenizer_revision": getattr(forecaster, "tokenizer_revision", "not_applicable"),
            "device": getattr(forecaster, "device", "unknown"),
            "torch_version": getattr(forecaster, "torch_version", "unknown"),
            "upstream_source_revision": getattr(forecaster, "source_revision", "unknown"),
            "sampling": {
                "temperature": getattr(forecaster, "temperature", None),
                "top_p": getattr(forecaster, "top_p", None),
                "sample_count": getattr(forecaster, "sample_count", None),
            },
            "quantile_levels": list(getattr(forecaster, "quantile_levels", [])),
            "forecast_count": sum(len(v) for v in scores.get(model_key, {}).values()),
            "failure_count": len(model_failures),
            "failures": model_failures,
            "metamorphic_failure_count": len(metamorphic_failures),
            "metamorphic_failures": metamorphic_failures,
        }

    model_status = (
        "not_run" if forecaster is None else "complete" if not model_failures else "partial"
    )
    metamorphic_status = (
        "not_run" if forecaster is None else "complete" if not metamorphic_failures else "partial"
    )
    return {
        "title": "Kronos Reliability Lab synthetic controls",
        "implementation_sha256": implementation_hash.hexdigest(),
        "implementation_files": list(implementation_files),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "protocol_sha256": protocol_hash(),
        "seed": BASE_SEED,
        "model_status": model_status,
        "metamorphic_status": metamorphic_status,
        "model": model_info,
        "note": "Synthetic diagnostic only. No market or profitability claim.",
        "metrics": summary,
        "paired_comparisons": paired_differences,
        "paired_realized_variance_comparisons": paired_realized_variance_differences,
        "scenario_family_comparisons": family_comparisons,
        "path_results": path_results,
        "metamorphic": {
            "scale_return_ratio_max_abs_diff": None
            if not metamorphic_differences["scale"]
            else max(metamorphic_differences["scale"]),
            "scale_point_comparisons": len(metamorphic_differences["scale"]),
            "translation_return_ratio_max_abs_diff": None
            if not metamorphic_differences["translation"]
            else max(metamorphic_differences["translation"]),
            "translation_point_comparisons": len(metamorphic_differences["translation"]),
        },
    }
