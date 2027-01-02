"""Self-contained HTML report with clear metric definitions and an SVG chart."""

from html import escape


def render_report(result: dict) -> str:
    rows = []
    variance_rows = []
    labels, bars = [], []
    for model, scenarios in result["metrics"].items():
        for scenario, metrics in scenarios.items():
            interval = metrics["mean_abs_cumulative_log_return_error"]
            rows.append(
                f"<tr><td>{escape(model)}</td><td>{escape(scenario)}</td>"
                f"<td>{interval['mean']:.6f}</td>"
                f"<td>{interval['low_95']:.6f}–{interval['high_95']:.6f}</td>"
                f"<td>{metrics['n_paths']}</td></tr>"
            )
            variance = metrics["realized_variance_absolute_error"]
            variance_rows.append(
                f"<tr><td>{escape(model)}</td><td>{escape(scenario)}</td>"
                f"<td>{variance['mean']:.6f}</td>"
                f"<td>{variance['low_95']:.6f}–{variance['high_95']:.6f}</td>"
                f"<td>{metrics['n_paths']}</td></tr>"
            )
            labels.append(f"{model} · {scenario}")
            bars.append(interval["mean"])
    max_value = max(bars, default=1.0) or 1.0
    svg_rows = [
        f'<text x="8" y="{25 + i * 28}" font-size="12">{escape(label)}</text>'
        f'<rect x="270" y="{12 + i * 28}" width="{int(300 * value / max_value)}" '
        f'height="16" rx="4" fill="#2b7a78"/>'
        f'<text x="{278 + int(300 * value / max_value)}" y="{25 + i * 28}" '
        f'font-size="11">{value:.4f}</text>'
        for i, (label, value) in enumerate(zip(labels, bars))
    ]
    pair_rows = []
    for scenario, comparisons in result["paired_comparisons"].items():
        values = []
        for name, interval in comparisons.items():
            values.append(
                f"{escape(name)} = {interval['mean']:.6f} "
                f"[{interval['low_95']:.6f}, {interval['high_95']:.6f}]"
            )
        pair_rows.append(f"<li><strong>{escape(scenario)}</strong> {' · '.join(values)}</li>")
    variance_pair_rows = []
    for scenario, comparisons in result["paired_realized_variance_comparisons"].items():
        values = []
        for name, interval in comparisons.items():
            values.append(
                f"{escape(name)} = {interval['mean']:.6f} "
                f"[{interval['low_95']:.6f}, {interval['high_95']:.6f}]"
            )
        variance_pair_rows.append(
            f"<li><strong>{escape(scenario)}</strong> {' · '.join(values)}</li>"
        )

    family_rows = []
    for family, data in result["scenario_family_comparisons"].items():
        for name, interval in data["comparisons"].items():
            family_rows.append(
                f"<tr><td>{escape(family)}</td><td>{escape(name)}</td>"
                f"<td>{interval['mean']:.6f}</td>"
                f"<td>{interval['low_95']:.6f}–{interval['high_95']:.6f}</td>"
                f"<td>{interval['n_paths']}</td></tr>"
            )

    probabilistic_rows = []
    for model_name, scenarios in result["metrics"].items():
        for scenario_name, metrics in scenarios.items():
            probabilistic = metrics.get("probabilistic")
            if probabilistic is None:
                continue
            coverage = probabilistic["coverage_80"]
            width = probabilistic["interval_width_80"]
            crossings = (
                f"{probabilistic['quantile_crossing_count']} / "
                f"{probabilistic['forecast_points']}"
            )
            for level, interval in probabilistic["pinball_loss"].items():
                probabilistic_rows.append(
                    f"<tr><td>{escape(model_name)}</td><td>{escape(scenario_name)}</td>"
                    f"<td>{escape(level)}</td><td>{interval['mean']:.6f} "
                    f"({interval['low_95']:.6f}–{interval['high_95']:.6f})</td>"
                    f"<td>{coverage['mean']:.3f} "
                    f"({coverage['low_95']:.3f}–{coverage['high_95']:.3f})</td>"
                    f"<td>{width['mean']:.6f} "
                    f"({width['low_95']:.6f}–{width['high_95']:.6f})</td>"
                    f"<td>{crossings}</td><td>{probabilistic['n_paths']}</td></tr>"
                )

    model = result["model"]
    model_line = "No model checkpoint was loaded."
    if model:
        model_line = (
            f"{escape(model['id'])} at <code>{escape(model['revision'])}</code>, "
            f"device {escape(model['device'])}, source <code>"
            f"{escape(model['upstream_source_revision'])}</code>. "
            f"Forecasts {model['forecast_count']}, failures {model['failure_count']}. "
            f"Metamorphic checks {escape(result['metamorphic_status'])}."
        )
    metamorphic = result["metamorphic"]
    scale_text = "not run" if metamorphic["scale_return_ratio_max_abs_diff"] is None else (
        f"max difference {metamorphic['scale_return_ratio_max_abs_diff']:.3g} "
        f"across {metamorphic['scale_point_comparisons']} horizon points"
    )
    shift_text = "not run" if metamorphic["translation_return_ratio_max_abs_diff"] is None else (
        f"max difference {metamorphic['translation_return_ratio_max_abs_diff']:.3g} "
        f"across {metamorphic['translation_point_comparisons']} horizon points"
    )
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Kronos Reliability Lab</title><style>
body{{font:16px/1.55 system-ui,sans-serif;max-width:1040px;margin:36px auto;padding:0 20px;color:#17262b}}
h1{{font-size:2.2rem;line-height:1.15}}.callout{{background:#eef7f6;padding:18px;border-radius:12px}}
table{{border-collapse:collapse;width:100%;margin:20px 0}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #d8e0e2}}
svg{{width:100%;height:auto;background:#f8faf9;border-radius:12px}}small{{color:#58696d}}code{{overflow-wrap:anywhere}}
</style></head><body><main><small>MODEL AUDIT · CONTROLLED SYNTHETIC PROCESSES</small>
<h1>How does the model compare with simple forecasts?</h1>
<p class="callout">This report compares the mean absolute cumulative log-return error at each forecast step. It is the distance between actual and predicted log returns from the forecast origin, averaged over the 16-step horizon. Lower values mean lower error. The step-direction score uses adjacent close-to-close returns, excludes flat actual steps, and counts a forecast tie as incorrect. It is secondary. These results do not show a trading edge or predict market returns.</p>
<h2>Forecast error by scenario</h2>
<svg viewBox="0 0 680 {max(70, len(bars) * 28 + 14)}" role="img" aria-label="Mean absolute cumulative log-return error by model and scenario">{''.join(svg_rows)}</svg>
<h2>Path-level results</h2>
<table><thead><tr><th>Forecast</th><th>Scenario</th><th>Mean error</th><th>95% path-bootstrap interval</th><th>Independent paths</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Paired forecast differences</h2><p>Each value is the first forecast minus the second forecast. Negative values favor the first forecast. The bootstrap resamples matched paths.</p><ul>{''.join(pair_rows)}</ul>
<h2>Grouped stress-family differences</h2><p>These descriptive groups combine the frozen scenarios listed in the run protocol. Each difference is the first forecast minus the second. Negative values favor the first forecast. Intervals resample independent paths, not individual forecast steps. Grouped results can hide differences between scenarios, so use them with the scenario-level table above.</p>
<table><thead><tr><th>Scenario family</th><th>Paired comparison</th><th>Mean difference</th><th>95% path-bootstrap interval</th><th>Independent paths</th></tr></thead><tbody>{''.join(family_rows)}</tbody></table>
{'' if not probabilistic_rows else '<h2>Chronos-3 probabilistic forecast checks</h2><p>Pinball loss, coverage, and interval width use cumulative log returns from the forecast origin. The q0.1–q0.9 interval has nominal 80% coverage. Intervals bootstrap independent paths, not forecast points. A crossing occurs when adjacent predicted quantiles are out of order.</p><table><thead><tr><th>Model</th><th>Scenario</th><th>Quantile</th><th>Pinball loss, mean (95% path interval)</th><th>80% interval coverage (95% path interval)</th><th>Width (95% path interval)</th><th>Crossings / points</th><th>Paths</th></tr></thead><tbody>' + ''.join(probabilistic_rows) + '</tbody></table>'}
<h2>Secondary realized-variance diagnostic</h2><p>For each path, realized variance is the sum of squared close-to-close log returns over the horizon, following the paper's price-path approach. This score compares one forecast path with one realized path. It does not measure calibration of a forecast distribution. Lower absolute error is better.</p>
<table><thead><tr><th>Forecast</th><th>Scenario</th><th>Mean absolute variance error</th><th>95% path-bootstrap interval</th><th>Independent paths</th></tr></thead><tbody>{''.join(variance_rows)}</tbody></table>
<h3>Paired realized-variance differences</h3><p>Each value is the first forecast minus the second. Negative values favor the first forecast.</p><ul>{''.join(variance_pair_rows)}</ul>
<h2>Metamorphic checks</h2><p>Price scaling by 3, relative forecast change: {escape(scale_text)}.</p><p>Adding 75 to every price, relative forecast change: {escape(shift_text)}. Each model check covers five paths per scenario, 30 total paths.</p>
<h2>Run provenance</h2><p>Protocol <code>{result['protocol_sha256']}</code>. Implementation <code>{result['implementation_sha256']}</code>. Status <strong>{result['model_status']}</strong>.</p><p>{model_line}</p>
<small>Deterministic synthetic diagnostic. No investment advice.</small></main></body></html>'''
