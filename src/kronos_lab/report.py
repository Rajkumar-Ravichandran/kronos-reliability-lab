"""Small self-contained HTML report with inline SVG visualization."""
from html import escape


def render_report(result: dict) -> str:
    rows = []
    labels, bars = [], []
    for model, scenarios in result["metrics"].items():
        for scenario, metrics in scenarios.items():
            ci = metrics["mae_log_return"]
            rows.append(f"<tr><td>{escape(model)}</td><td>{escape(scenario)}</td><td>{ci['mean']:.6f}</td><td>{ci['low_95']:.6f}–{ci['high_95']:.6f}</td><td>{metrics['n_paths']}</td></tr>")
            labels.append(f"{model} · {scenario}")
            bars.append(ci["mean"])
    max_value = max(bars, default=1) or 1
    svg_rows = [f'<text x="8" y="{25+i*28}" font-size="12">{escape(label)}</text><rect x="190" y="{12+i*28}" width="{int(330*value/max_value)}" height="16" rx="4" fill="#2b7a78"/><text x="{198+int(330*value/max_value)}" y="{25+i*28}" font-size="11">{value:.4f}</text>' for i, (label, value) in enumerate(zip(labels, bars))]
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Kronos Reliability Lab</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#17262b}}h1{{font-size:2.4rem}}.callout{{background:#eef7f6;padding:18px;border-radius:12px}}table{{border-collapse:collapse;width:100%;margin:20px 0}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #d8e0e2}}svg{{width:100%;height:auto;background:#f8faf9;border-radius:12px}}small{{color:#58696d}}</style><main><small>MODEL AUDIT · SYNTHETIC CONTROLS</small><h1>Does the forecast beat a simple rule?</h1><p class="callout">This report measures forecast error on controlled, generated candle paths. Lower values indicate lower error. Results do not show a trading edge or predict market returns.</p><h2>Log-return error by scenario</h2><svg viewBox="0 0 650 {max(60, len(bars)*28+12)}" role="img" aria-label="Bar chart of mean log return error">{''.join(svg_rows)}</svg><h2>Path-level results</h2><table><thead><tr><th>Forecast</th><th>Scenario</th><th>Mean error</th><th>95% bootstrap interval</th><th>Independent paths</th></tr></thead><tbody>{''.join(rows)}</tbody></table><h2>Paired baseline comparison</h2><p>Drift-minus-zero mean error per scenario. Negative values favor the context-drift forecast. Values are paired by generated path.</p><ul>{''.join(f"<li>{escape(name)}: {stats['drift_minus_zero_mae_log_return']['mean']:.6f} (95% interval {stats['drift_minus_zero_mae_log_return']['low_95']:.6f} to {stats['drift_minus_zero_mae_log_return']['high_95']:.6f})</li>" for name, stats in result['paired_comparisons'].items())}</ul><h2>Stability check</h2><p>Maximum ratio difference after multiplying every price by 3: <strong>{result['metamorphic']['scale_return_ratio_max_abs_diff']:.3g}</strong>. Additive-shift stress difference: <strong>{result['metamorphic']['translation_return_ratio_max_abs_diff']:.3g}</strong>.</p><p>Protocol hash <code>{result['protocol_sha256']}</code>. Model status <strong>{result['model_status']}</strong>.</p><small>Reproducible synthetic diagnostic. No investment advice.</small></main></html>'''
