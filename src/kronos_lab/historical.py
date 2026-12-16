"""Quarterly walk-forward diagnostics on a fixed daily OHLCV panel."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import date, datetime, time
from pathlib import Path

from .metrics import drift_forecast, moving_block_bootstrap_interval, score_forecast, zero_return
from .real_data import DailySeries, panel_fingerprint
from .volatility import evaluate_volatility

DATASET_DOI = "10.5281/zenodo.20192822"
DATASET_URL = f"https://doi.org/{DATASET_DOI}"
START_DATE = date(2017, 1, 1)
END_DATE = date(2025, 3, 31)
CONTEXT_LENGTH = 90
HORIZON = 10
BOOTSTRAP_BLOCK_LENGTH = 4
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261216
METRICS = (
    "mean_abs_cumulative_log_return_error",
    "close_level_ape",
    "step_directional_accuracy",
    "forecast_drift_bias",
)


def quarter_starts(start: date = START_DATE, end: date = END_DATE) -> list[date]:
    result = []
    month = ((start.month - 1) // 3) * 3 + 1
    year = start.year
    while True:
        current = date(year, month, 1)
        if current > end:
            break
        if current >= start:
            result.append(current)
        month += 3
        if month > 12:
            month = 1
            year += 1
    return result


def _quarterly_origins(series: DailySeries, start: date, end: date) -> list[date]:
    """Use each quarter's first available shared session as its evaluation origin."""
    available = [day for day in series.dates if start <= day <= end]
    seen = set()
    origins = []
    for day in available:
        key = (day.year, (day.month - 1) // 3)
        if key not in seen:
            seen.add(key)
            origins.append(date(day.year, key[1] * 3 + 1, 1))
    return origins


def protocol_hash() -> str:
    protocol = {
        "dataset_doi": DATASET_DOI,
        "start_date": START_DATE.isoformat(),
        "end_date": END_DATE.isoformat(),
        "origin_rule": "first_shared_trading_session_on_or_after_quarter_start",
        "context_length": CONTEXT_LENGTH,
        "horizon": HORIZON,
        "target": "Close",
        "baselines": ["zero_return", "context_drift"],
        "model": ["NeoQuasar/Kronos-mini", "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"],
        "tokenizer": ["NeoQuasar/Kronos-Tokenizer-2k", "26966d0035065a0cae0ebad7af8ece35bc1fb51c"],
        "sampling": {"temperature": 0.6, "top_p": 0.9, "sample_count": 10},
        "primary_metric": METRICS[0],
        "bootstrap": {
            "method": "circular_moving_block",
            "block_length_quarters": BOOTSTRAP_BLOCK_LENGTH,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
        },
    }
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def _window(series: DailySeries, quarter_start: date, context_length: int, horizon: int):
    origin = next((i for i, day in enumerate(series.dates) if day >= quarter_start), None)
    if origin is None:
        return None
    context_start = origin - context_length + 1
    target_end = origin + 1 + horizon
    if context_start < 0 or target_end > len(series.dates):
        return None
    return origin, context_start, target_end


def _evaluate_one(series, quarter_start, forecaster, context_length, horizon):
    indices = _window(series, quarter_start, context_length, horizon)
    quarter = f"{quarter_start.year}-Q{(quarter_start.month - 1) // 3 + 1}"
    if indices is None:
        return {"status": "incomplete_window", "ticker": series.ticker, "quarter": quarter}, None
    origin, context_start, target_end = indices
    context = list(series.candles[context_start : origin + 1])
    actual = [c.close for c in series.candles[origin + 1 : target_end]]
    last_close = context[-1].close
    x_times = [datetime.combine(d, time.min) for d in series.dates[context_start : origin + 1]]
    y_times = [datetime.combine(d, time.min) for d in series.dates[origin + 1 : target_end]]
    seed = int.from_bytes(hashlib.sha256(f"{series.ticker}:{quarter}".encode()).digest()[:8], "big")
    forecasts = {
        "zero_return": zero_return([c.close for c in context], horizon),
        "context_drift": drift_forecast([c.close for c in context], horizon),
    }
    base = {
        "status": "complete",
        "ticker": series.ticker,
        "quarter": quarter,
        "origin_date": series.dates[origin].isoformat(),
        "target_start": series.dates[origin + 1].isoformat(),
        "target_end": series.dates[target_end - 1].isoformat(),
        "seed": seed,
        "scores": {name: score_forecast(actual, pred, last_close) for name, pred in forecasts.items()},
    }
    model_case = None
    if forecaster is not None:
        try:
            prediction = forecaster(
                context,
                context_start=0,
                context_end=len(context),
                horizon=horizon,
                seed=seed,
                x_timestamps=x_times,
                y_timestamps=y_times,
            )
            model_case = {
                "status": "complete",
                "ticker": series.ticker,
                "quarter": quarter,
                "origin_date": base["origin_date"],
                "target_start": base["target_start"],
                "target_end": base["target_end"],
                "seed": seed,
                "scores": {"kronos": score_forecast(actual, prediction, last_close)},
                "actual_close": actual,
                "predicted_close": prediction,
            }
        except Exception as exc:  # noqa: BLE001 - record one failed forecast and continue
            model_case = {
                "status": "failed",
                "ticker": series.ticker,
                "quarter": quarter,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return base, model_case


def run_historical(
    panel: dict[str, DailySeries],
    *,
    forecaster=None,
    start: date = START_DATE,
    end: date = END_DATE,
    context_length: int = CONTEXT_LENGTH,
    horizon: int = HORIZON,
    block_length: int = BOOTSTRAP_BLOCK_LENGTH,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict:
    if not panel:
        raise ValueError("at least one ticker is required")
    if context_length < 2 or horizon < 1:
        raise ValueError("context_length must be >= 2 and horizon must be positive")
    if start > end:
        raise ValueError("start must be on or before end")

    baseline_cases, model_cases, skipped = [], [], []
    origin_dates = set()
    for _, series in sorted(panel.items()):
        ticker_origins = _quarterly_origins(series, start, end)
        origin_dates.update(ticker_origins)
        for quarter_start in ticker_origins:
            baseline, model = _evaluate_one(series, quarter_start, forecaster, context_length, horizon)
            if baseline["status"] != "complete":
                skipped.append({"ticker": series.ticker, "quarter": baseline["quarter"]})
                continue
            baseline_cases.append(baseline)
            if model is not None:
                model_cases.append(model)

    model_success = [case for case in model_cases if case["status"] == "complete"]
    model_failures = [case for case in model_cases if case["status"] == "failed"]
    all_cases = {"zero_return": baseline_cases, "context_drift": baseline_cases}
    if forecaster is not None:
        all_cases["kronos"] = model_success

    quarterly: dict[str, dict[str, list[float]]] = {
        model: {} for model in all_cases
    }
    per_ticker: dict[str, dict[str, dict[str, list[float]]]] = {
        model: {} for model in all_cases
    }
    case_by_model: dict[str, dict[tuple[str, str], dict]] = {model: {} for model in all_cases}
    for model, cases in all_cases.items():
        for case in cases:
            score = case["scores"].get(model)
            if score is None:
                continue
            key = (case["ticker"], case["quarter"])
            case_by_model[model][key] = case
            for metric in METRICS:
                value = score[metric]
                if value is not None:
                    quarterly[model].setdefault(metric, {}).setdefault(case["quarter"], []).append(value)
                    per_ticker[model].setdefault(case["ticker"], {}).setdefault(metric, []).append(value)

    summaries = {}
    for model, cases in all_cases.items():
        overall, ticker_metrics = {}, {}
        for metric in METRICS:
            quarter_values = {
                quarter: _mean(values)
                for quarter, values in quarterly[model].get(metric, {}).items()
            }
            ordered = [quarter_values[q] for q in sorted(quarter_values)]
            overall[metric] = {
                "mean": _mean(ordered),
                "n_quarters": len(ordered),
                "n_asset_quarters": sum(
                    1 for case in cases if case["scores"].get(model, {}).get(metric) is not None
                ),
                "quarter_block_bootstrap_95": _bootstrap_or_none(
                    ordered, seed=BOOTSTRAP_SEED, replicates=replicates, block_length=block_length
                ),
            }
        by_quarter = {}
        for metric in METRICS:
            for quarter, values in sorted(quarterly[model].get(metric, {}).items()):
                by_quarter.setdefault(quarter, {})[metric] = _mean(values)
        for ticker, metrics in sorted(per_ticker[model].items()):
            ticker_metrics[ticker] = {metric: _mean(values) for metric, values in metrics.items()}
        summaries[model] = {
            "overall": overall,
            "by_ticker": ticker_metrics,
            "by_quarter": by_quarter,
        }

    paired = {}
    comparisons = [("context_drift", "zero_return")]
    if forecaster is not None:
        comparisons.extend([("kronos", "zero_return"), ("kronos", "context_drift")])
    for first, second in comparisons:
        shared = case_by_model[first].keys() & case_by_model[second].keys()
        by_quarter: dict[str, list[float]] = {}
        for ticker, quarter in shared:
            a = case_by_model[first][(ticker, quarter)]["scores"][first][METRICS[0]]
            b = case_by_model[second][(ticker, quarter)]["scores"][second][METRICS[0]]
            by_quarter.setdefault(quarter, []).append(a - b)
        quarter_keys = sorted(by_quarter)
        differences = [_mean(by_quarter[q]) for q in quarter_keys]
        paired[f"{first}_minus_{second}"] = {
            "mean": _mean(differences),
            "n_asset_quarters": len(shared),
            "n_quarters": len(quarter_keys),
            "quarter_keys": quarter_keys,
            "quarterly_difference": differences,
            "moving_block_bootstrap_95": _bootstrap_or_none(
                differences,
                seed=BOOTSTRAP_SEED,
                replicates=replicates,
                block_length=block_length,
            ),
        }

    project_root = Path(__file__).resolve().parents[2]
    implementation_files = (
        "src/kronos_lab/historical.py",
        "src/kronos_lab/real_data.py",
        "src/kronos_lab/metrics.py",
        "src/kronos_lab/kronos_adapter.py",
        "src/kronos_lab/historical_report.py",
        "src/kronos_lab/data.py",
        "src/kronos_lab/volatility.py",
    )
    implementation = hashlib.sha256()
    for relative in implementation_files:
        implementation.update(relative.encode())
        implementation.update((project_root / relative).read_bytes())
    dates = next(iter(panel.values())).dates
    model_info = None
    if forecaster is not None:
        model_info = {
            "id": getattr(forecaster, "model_id", "custom forecaster"),
            "revision": getattr(forecaster, "model_revision", "unknown"),
            "tokenizer_id": getattr(forecaster, "tokenizer_id", "unknown"),
            "tokenizer_revision": getattr(forecaster, "tokenizer_revision", "unknown"),
            "device": getattr(forecaster, "device", "unknown"),
            "torch_version": getattr(forecaster, "torch_version", "unknown"),
            "upstream_source_revision": getattr(forecaster, "source_revision", "unknown"),
            "sampling": {
                "temperature": getattr(forecaster, "temperature", None),
                "top_p": getattr(forecaster, "top_p", None),
                "sample_count": getattr(forecaster, "sample_count", None),
            },
            "forecast_success_count": len(model_success),
            "forecast_failure_count": len(model_failures),
            "failures": model_failures,
        }
    volatility = evaluate_volatility(
        panel,
        model_cases,
        start=start,
        end=end,
    )
    return {
        "title": "Kronos Reliability Lab historical OHLCV diagnostic",
        "protocol_sha256": protocol_hash(),
        "implementation_sha256": implementation.hexdigest(),
        "implementation_files": list(implementation_files),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "data": {
            "doi": DATASET_DOI,
            "url": DATASET_URL,
            "tickers": sorted(panel),
            "ticker_count": len(panel),
            "shared_session_count": len(dates),
            "first_shared_session": dates[0].isoformat(),
            "last_shared_session": dates[-1].isoformat(),
            "input_sha256": panel_fingerprint(panel),
            "eval_start": start.isoformat(),
            "eval_end": end.isoformat(),
            "completed_asset_quarters": len(baseline_cases),
            "skipped_windows": skipped,
        },
        "protocol": {
            "context_length_sessions": context_length,
            "forecast_horizon_sessions": horizon,
            "origins_per_ticker": len(origin_dates),
            "origins": [q.isoformat() for q in sorted(origin_dates)],
            "primary_metric": METRICS[0],
            "bootstrap": {
                "method": "circular_moving_block",
                "block_length_quarters": block_length,
                "replicates": replicates,
                "seed": BOOTSTRAP_SEED,
            },
            "no_filled_sessions": True,
        },
        "model_status": "not_run" if forecaster is None else "complete" if not model_failures else "partial",
        "model": model_info,
        "metrics": summaries,
        "volatility_proxy": volatility,
        "paired_comparisons": paired,
        "case_scores": baseline_cases,
        "model_case_results": model_cases,
        "limitations": [
            "The fixed dataset contains 20 selected equities and is not a point-in-time universe.",
            "The source data ends in March 2025. Kronos pretraining dates are not disclosed, so pretraining overlap is unknown.",
            "Close prices omit dividends. This is not a total-return or portfolio evaluation.",
            "Quarterly clusters are few. Moving-block intervals are exploratory and do not prove model superiority.",
            "No missing sessions were filled. Only dates shared by every selected ticker were evaluated.",
            "Forecast accuracy does not establish profitability or support investment decisions.",
        ],
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _bootstrap_or_none(values, *, seed, replicates, block_length):
    if len(values) < 2:
        return None
    return moving_block_bootstrap_interval(
        values,
        seed=seed,
        replicates=replicates,
        block_length=min(block_length, len(values)),
    )
