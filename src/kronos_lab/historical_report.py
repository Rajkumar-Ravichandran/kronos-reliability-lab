"""Self-contained HTML summary for a historical diagnostic run."""
from __future__ import annotations

import html
import json


def render_historical_report(result: dict) -> str:
    metrics = result["metrics"]
    models = list(metrics)
    primary = result["protocol"]["primary_metric"]
    labels = {
        "zero_return": "Zero return",
        "context_drift": "Context drift",
        "kronos": "Kronos",
    }
    rows = []
    for model in models:
        score = metrics[model]["overall"][primary]
        interval = score["quarter_block_bootstrap_95"]
        interval_text = "Not available"
        if interval:
            interval_text = f"[{interval['low_95']:.5f}, {interval['high_95']:.5f}]"
        rows.append(
            "<tr><th>" + html.escape(labels.get(model, model)) + "</th>"
            + f"<td>{score['mean']:.5f}</td><td>{score['n_asset_quarters']}</td>"
            + f"<td>{score['n_quarters']}</td><td>{interval_text}</td></tr>"
        )
    comparisons = []
    for name, comparison in result["paired_comparisons"].items():
        interval = comparison["moving_block_bootstrap_95"]
        range_text = "Not available" if interval is None else (
            f"[{interval['low_95']:.5f}, {interval['high_95']:.5f}]"
        )
        comparisons.append(
            f"<tr><th>{html.escape(name.replace('_', ' '))}</th>"
            f"<td>{comparison['mean']:.5f}</td><td>{comparison['n_asset_quarters']}</td>"
            f"<td>{range_text}</td></tr>"
        )
    ticker_rows = []
    for model in models:
        for ticker, scores in sorted(metrics[model]["by_ticker"].items()):
            value = scores.get(primary)
            if value is not None:
                ticker_rows.append(
                    f"<tr><td>{html.escape(ticker)}</td><td>{html.escape(labels.get(model, model))}</td><td>{value:.5f}</td></tr>"
                )
    quarter_rows = []
    for model in models:
        for quarter, scores in sorted(metrics[model]["by_quarter"].items()):
            value = scores.get(primary)
            if value is not None:
                quarter_rows.append(
                    f"<tr><td>{html.escape(quarter)}</td><td>{html.escape(labels.get(model, model))}</td><td>{value:.5f}</td></tr>"
                )
    data = result["data"]
    model = result.get("model") or {}
    volatility = result.get("volatility_proxy") or {}
    volatility_labels = {
        "rolling_mean_22": "22-session mean",
        "persistence": "Persistence",
        "har_abs_return": "HAR absolute-return OLS",
        "kronos_close_derived": "Kronos close-derived",
    }
    volatility_rows = []
    for name, summary in volatility.get("summaries", {}).items():
        overall = summary["overall"]
        volatility_rows.append(
            f"<tr><th>{html.escape(volatility_labels.get(name, name))}</th>"
            f"<td>{overall['mae_absolute_return']:.6f}</td>"
            f"<td>{overall['rmse_absolute_return']:.6f}</td>"
            f"<td>{overall['qlike_squared_proxy']:.5f}</td>"
            f"<td>{summary['n_asset_quarters']}</td></tr>"
        )
    provenance = {
        "protocol_sha256": result["protocol_sha256"],
        "volatility_protocol_sha256": volatility.get("protocol_sha256"),
        "implementation_sha256": result["implementation_sha256"],
        "input_sha256": data["input_sha256"],
        "model": model,
        "environment": result["environment"],
    }
    warnings = "".join(f"<li>{html.escape(item)}</li>" for item in result["limitations"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kronos historical OHLCV diagnostic</title>
<style>
:root{{--ink:#17212b;--muted:#526171;--line:#d7e0e8;--blue:#174ea6;--bg:#f4f7fa;--card:#fff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,sans-serif}}
main{{max-width:1100px;margin:auto;padding:36px 22px 64px}}h1{{font-size:clamp(28px,4vw,42px);line-height:1.12;margin:8px 0 12px}}
h2{{font-size:21px;margin:0 0 16px}}p{{color:var(--muted)}}.eyebrow{{color:var(--blue);font-size:12px;font-weight:750;letter-spacing:.12em;text-transform:uppercase}}
.lede{{font-size:18px;max-width:780px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:28px 0}}
.card,section{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px}}
.value{{font-size:25px;font-weight:720}}.label{{font-size:13px;color:var(--muted)}}section{{margin-top:18px;overflow:hidden}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:11px 9px;text-align:left;border-bottom:1px solid var(--line)}}thead th{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}}
.scroll{{overflow-x:auto}}li{{margin:8px 0;color:var(--muted)}}code{{overflow-wrap:anywhere;font-size:12px}}footer{{margin-top:20px;color:var(--muted);font-size:13px}}
@media(max-width:600px){{main{{padding:24px 14px}}section{{padding:16px}}th,td{{padding:9px 7px}}}}
</style></head><body><main>
<div class="eyebrow">Offline evaluation · historical market data</div><h1>Kronos reliability lab</h1>
<p class="lede">A reproducible walk-forward diagnostic compares pinned model forecasts with simple baselines on a fixed OHLCV panel. It measures forecast error. It does not test a trading strategy.</p>
<div class="grid"><div class="card"><div class="label">Tickers</div><div class="value">{data['ticker_count']}</div></div>
<div class="card"><div class="label">Shared sessions</div><div class="value">{data['shared_session_count']:,}</div></div>
<div class="card"><div class="label">Asset-quarter forecasts</div><div class="value">{data['completed_asset_quarters']:,}</div></div>
<div class="card"><div class="label">Forecast horizon</div><div class="value">{result['protocol']['forecast_horizon_sessions']} sessions</div></div></div>
<section><h2>Primary result</h2><p>Mean absolute cumulative log-return error. Lower is better. Each quarter first averages available ticker scores, then quarters receive equal weight.</p><div class="scroll"><table><thead><tr><th>Forecast</th><th>Mean error</th><th>Asset-quarters</th><th>Quarters</th><th>95% quarter-block interval</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section><h2>One-session volatility-proxy result</h2><p>Target is the next session absolute close-to-close simple return. Lower scores are better. Overall values give each quarter equal weight. This is a daily proxy, not intraday realized volatility. HAR fallback cases: {volatility.get('har_fallback_count', 0)}. Kronos coverage across these origins: {volatility.get('kronos_forecast_success_count', 0)} complete, {volatility.get('kronos_forecast_failure_count', 0)} failed, {volatility.get('kronos_invalid_output_count', 0)} invalid, and {volatility.get('kronos_not_run_count', 0)} not run.</p><div class="scroll"><table><thead><tr><th>Forecast</th><th>MAE</th><th>RMSE</th><th>QLIKE</th><th>Asset-quarters</th></tr></thead><tbody>{''.join(volatility_rows) or '<tr><td colspan="5">No eligible quarterly origins</td></tr>'}</tbody></table></div></section>
<section><h2>How each forecast is scored</h2><svg role="img" aria-labelledby="flow-title flow-desc" viewBox="0 0 900 150" width="100%" height="150"><title id="flow-title">Walk-forward forecast timeline</title><desc id="flow-desc">Ninety historical shared sessions lead to an origin. The model forecasts the following ten shared sessions, which are then scored.</desc><rect x="18" y="42" width="500" height="52" rx="12" fill="#dce8f7"/><text x="268" y="74" text-anchor="middle" fill="#174ea6" font-size="18">90 shared sessions · context</text><line x1="518" y1="68" x2="570" y2="68" stroke="#526171" stroke-width="3"/><polygon points="570,68 558,61 558,75" fill="#526171"/><circle cx="600" cy="68" r="10" fill="#174ea6"/><text x="600" y="120" text-anchor="middle" fill="#526171" font-size="14">forecast origin</text><rect x="632" y="42" width="250" height="52" rx="12" fill="#d8f0e5"/><text x="757" y="74" text-anchor="middle" fill="#176548" font-size="18">10 sessions · scored</text></svg><p>Each origin is the first available shared trading session in its calendar quarter. The context includes the origin close. Target prices follow the origin. Missing sessions are never filled.</p></section>
<section><h2>Paired comparisons</h2><p>Negative values favor the first forecast in the comparison. The moving-block interval is exploratory.</p><div class="scroll"><table><thead><tr><th>Difference</th><th>Mean</th><th>Paired asset-quarters</th><th>95% interval</th></tr></thead><tbody>{''.join(comparisons)}</tbody></table></div></section>
<section><h2>Where errors vary</h2><p>These tables show primary error by ticker and quarter. Lower is better. They support inspection of concentration and time variation.</p><details><summary>Per-ticker results</summary><div class="scroll"><table><thead><tr><th>Ticker</th><th>Forecast</th><th>Mean error</th></tr></thead><tbody>{''.join(ticker_rows)}</tbody></table></div></details><details><summary>Per-quarter results</summary><div class="scroll"><table><thead><tr><th>Quarter</th><th>Forecast</th><th>Mean error</th></tr></thead><tbody>{''.join(quarter_rows)}</tbody></table></div></details></section>
<section><h2>Protocol and limits</h2><p>Context uses {result['protocol']['context_length_sessions']} shared sessions through the origin. The next {result['protocol']['forecast_horizon_sessions']} shared sessions form the target. No missing sessions are filled. Model status: <strong>{html.escape(result['model_status'])}</strong>.</p><ul>{warnings}</ul></section>
<section><h2>Reproducibility</h2><p>Input data fingerprint, run protocol, implementation, software environment and model revisions are recorded below. The local JSON contains per-case price values. Keep it private and outside version control.</p><details><summary>Show run provenance</summary><pre><code>{html.escape(json.dumps(provenance, indent=2, sort_keys=True))}</code></pre></details><p>Dataset source: <a href="{html.escape(data['url'])}">Zenodo record {html.escape(data['doi'])}</a>.</p></section>
<footer>Research diagnostic only. No investment recommendation or profitability claim.</footer>
</main></body></html>"""
