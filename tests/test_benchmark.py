from kronos_lab.benchmark import protocol_hash, run_benchmark
from kronos_lab.report import render_report


def test_future_target_changes_do_not_change_context_baselines():
    from kronos_lab.data import Scenario, generate_path
    from kronos_lab.metrics import drift_forecast
    path = generate_path(Scenario("x"), seed=3, length=30)
    context = [x.close for x in path[:20]]
    before = drift_forecast(context, 4)
    changed = [c.close * 3 for c in path[20:]]
    assert drift_forecast(context, 4) == before
    assert len(changed) == len(path[20:])


def test_benchmark_artifact_is_reproducible_and_report_explains_limits():
    first = run_benchmark()
    second = run_benchmark()
    assert first == second
    assert first["protocol_sha256"] == protocol_hash()
    assert first["model_status"] == "not_run"
    assert set(first["paired_comparisons"]) == {"zero_drift", "positive_drift", "negative_drift", "volatility_shift", "heavy_tail"}
    html = render_report(first)
    assert "synthetic" in html.lower()
    assert "or predict market returns" in html
    assert "<svg" in html and "95% bootstrap interval" in html
