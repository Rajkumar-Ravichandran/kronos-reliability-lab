from kronos_lab.benchmark import protocol_hash, run_benchmark
from kronos_lab.metrics import score_quantile_forecast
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
    assert "realized_variance_absolute_error" in first["metrics"]["zero_return"]["zero_drift"]
    assert set(first["paired_realized_variance_comparisons"]) == set(first["paired_comparisons"])
    assert set(first["scenario_family_comparisons"]) == {"drift", "volatility_shift", "heavy_tails"}
    assert (
        first["scenario_family_comparisons"]["drift"]["comparisons"][
            "context_drift_minus_zero_return"
        ]["n_paths"]
        == 60
    )
    assert (
        first["scenario_family_comparisons"]["volatility_shift"]["comparisons"][
            "context_drift_minus_zero_return"
        ]["n_paths"]
        == 40
    )
    assert set(first["paired_comparisons"]) == {
        "zero_drift",
        "positive_drift",
        "negative_drift",
        "volatility_shift_observed",
        "volatility_shift_unseen",
        "student_t_df3",
    }
    html = render_report(first)
    assert "synthetic" in html.lower()
    assert "or predict market returns" in html
    assert "<svg" in html and "95% path-bootstrap interval" in html
    assert "Secondary realized-variance diagnostic" in html
    assert "does not measure calibration of a forecast distribution" in html
    assert "Grouped stress-family differences" in html
    assert "Grouped results can hide differences between scenarios" in html


def test_forecaster_is_scored_on_all_paths_and_compared_with_baselines():
    class LastValueModel:
        model_id = "fixture/last-value"
        model_revision = "fixture-sha"
        tokenizer_id = "fixture/tokenizer"
        tokenizer_revision = "fixture-tokenizer-sha"
        device = "cpu"

        def __call__(self, candles, *, context_start, context_end, horizon, seed):
            return [candles[context_end - 1].close] * horizon

    result = run_benchmark(forecaster=LastValueModel())
    assert result["model_status"] == "complete"
    assert result["model"]["forecast_count"] == 120
    assert result["model"]["failure_count"] == 0
    assert result["metrics"]["kronos"]["zero_drift"]["n_paths"] == 20
    assert len(result["path_results"]["kronos"]["zero_drift"]) == 20
    assert len(result["path_results"]["kronos"]["zero_drift"][0]["predicted_close"]) == 16
    assert "kronos_minus_zero_return" in result["paired_comparisons"]["zero_drift"]
    assert (
        "kronos_minus_zero_return" in result["paired_realized_variance_comparisons"]["zero_drift"]
    )
    assert (
        "kronos_minus_context_drift"
        in result["scenario_family_comparisons"]["drift"]["comparisons"]
    )
    assert (
        result["scenario_family_comparisons"]["drift"]["comparisons"]["kronos_minus_context_drift"][
            "n_paths"
        ]
        == 60
    )
    assert result["metamorphic"]["scale_point_comparisons"] == 480


def test_chronos3_forecaster_uses_its_own_model_key_in_reports():
    class Chronos3Fixture:
        model_key = "chronos3"
        model_id = "amazon/chronos-3-tiny"
        model_revision = "fixture-sha"
        tokenizer_id = "not_applicable"
        tokenizer_revision = "not_applicable"
        device = "cpu"
        torch_version = "fixture"
        source_revision = "fixture"

        def __call__(self, candles, *, context_start, context_end, horizon, seed):
            close = candles[context_end - 1].close
            return [close] * horizon

        def predict_distribution(self, candles, *, context_start, context_end, horizon, seed):
            close = candles[context_end - 1].close
            return {
                "0.1": [close * 0.99] * horizon,
                "0.5": [close] * horizon,
                "0.9": [close * 1.01] * horizon,
            }

    result = run_benchmark(forecaster=Chronos3Fixture())
    assert result["model_status"] == "complete"
    assert result["model"]["forecast_count"] == 120
    assert result["metrics"]["chronos3"]["zero_drift"]["n_paths"] == 20
    assert "chronos3_minus_zero_return" in result["paired_comparisons"]["zero_drift"]
    assert "chronos3_minus_context_drift" in result["scenario_family_comparisons"]["drift"]["comparisons"]
    assert "chronos3" in render_report(result)
    probabilistic = result["metrics"]["chronos3"]["zero_drift"]["probabilistic"]
    assert probabilistic["n_paths"] == 20
    assert probabilistic["forecast_points"] == 320
    assert probabilistic["quantile_crossing_count"] == 0
    assert set(probabilistic["pinball_loss"]) == {"0.1", "0.5", "0.9"}
    assert len(result["path_results"]["chronos3"]["zero_drift"][0]["quantile_predictions"]["0.9"]) == 16
    assert "Chronos-3 probabilistic forecast checks" in render_report(result)


def test_quantile_scores_use_path_values_and_report_crossings():
    score = score_quantile_forecast(
        [110.0, 90.0],
        {
            "0.1": [100.0, 95.0],
            "0.5": [105.0, 100.0],
            "0.9": [120.0, 110.0],
        },
        100.0,
    )
    assert score["coverage_80"] == 0.5
    assert score["forecast_points"] == 2
    assert score["quantile_crossings"] == 0
    assert score["interval_width_80"] > 0
    assert set(score["pinball_loss"]) == {"0.1", "0.5", "0.9"}

    crossed = score_quantile_forecast(
        [101.0, 99.0],
        {
            "0.1": [102.0, 98.0],
            "0.5": [101.0, 99.0],
            "0.9": [100.0, 100.0],
        },
        100.0,
    )
    assert crossed["quantile_crossings"] == 1
