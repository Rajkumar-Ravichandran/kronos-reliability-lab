import math
import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from kronos_lab.chronos3_adapter import (
    MODEL_ID,
    MODEL_REVISION,
    Chronos3Forecaster,
    load_chronos3,
    validate_close_forecasts,
    validate_quantile_forecasts,
)
from kronos_lab.data import Candle


def test_checkpoint_revision_is_a_full_commit_id():
    assert MODEL_ID == "amazon/chronos-3-tiny"
    assert len(MODEL_REVISION) == 40
    assert all(character in "0123456789abcdef" for character in MODEL_REVISION)


def test_loader_rejects_moving_model_revision_before_import(monkeypatch):
    with pytest.raises(ValueError, match="full 40-character commit ID"):
        load_chronos3(model_revision="main", device="cpu")


def test_close_outputs_require_exact_horizon_and_positive_finite_values():
    assert validate_close_forecasts([1, 2], 2) == [1.0, 2.0]
    with pytest.raises(ValueError, match="Expected 2"):
        validate_close_forecasts([1], 2)
    for invalid in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="invalid close"):
            validate_close_forecasts([1.0, invalid], 2)


def test_quantile_outputs_require_all_levels_and_exact_horizon():
    frame = pd.DataFrame({"0.1": [9, 10], "0.5": [10, 11], "0.9": [11, 12]})
    assert validate_quantile_forecasts(frame, 2) == {
        "0.1": [9.0, 10.0],
        "0.5": [10.0, 11.0],
        "0.9": [11.0, 12.0],
    }
    with pytest.raises(ValueError, match="no 0.9 quantile column"):
        validate_quantile_forecasts(frame.drop(columns="0.9"), 2)
    with pytest.raises(ValueError, match="Expected 2"):
        validate_quantile_forecasts(frame.iloc[:1], 2)


def test_adapter_passes_only_context_and_reads_median_predictions():
    candles = [
        Candle(index, close, close + 1, close - 1, close, 100)
        for index, close in enumerate((10, 11, 12))
    ]
    timestamps = pd.date_range("2025-01-01", periods=2, freq="h")
    calls = []

    class Pipeline:
        def predict_df(self, context_df, **kwargs):
            calls.append((context_df.copy(), kwargs))
            return pd.DataFrame(
                {
                    "item_id": ["kronos-lab-path"] * 2,
                    "predictions": [12.5, 13.0],
                    "0.1": [12.0, 12.5],
                    "0.5": [12.5, 13.0],
                    "0.9": [13.0, 13.5],
                }
            )

    model = Chronos3Forecaster(
        Pipeline(), model_id=MODEL_ID, model_revision=MODEL_REVISION, device="cpu"
    )
    result = model(
        candles,
        context_start=0,
        context_end=2,
        horizon=2,
        seed=44,
        x_timestamps=timestamps,
    )

    assert result == [12.5, 13.0]
    frame, options = calls[0]
    assert frame["target"].tolist() == [10, 11]
    assert frame["timestamp"].tolist() == list(timestamps)
    assert options == {
        "prediction_length": 2,
        "quantile_levels": [0.1, 0.5, 0.9],
        "id_column": "item_id",
        "timestamp_column": "timestamp",
        "target": "target",
    }


def test_loader_pins_model_revision_and_sets_eval_mode(monkeypatch):
    calls = []

    class Model:
        def eval(self):
            calls.append(("eval",))

    class Pipeline:
        model = Model()

        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append(("load", model_id, kwargs))
            return cls()

    chronos_module = ModuleType("chronos")
    chronos_module.Chronos3Pipeline = Pipeline
    torch_module = ModuleType("torch")
    torch_module.__version__ = "fixture"
    torch_module.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "chronos", chronos_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    model = load_chronos3(device="cpu")

    assert model.model_id == MODEL_ID
    assert model.model_revision == MODEL_REVISION
    assert model.device == "cpu"
    assert calls == [
        ("load", MODEL_ID, {"revision": MODEL_REVISION, "device_map": "cpu"}),
        ("eval",),
    ]
