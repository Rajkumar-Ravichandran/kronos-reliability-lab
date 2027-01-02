"""Optional adapter for the pinned Amazon Chronos-3 Tiny checkpoint."""

from __future__ import annotations

import math
import re
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

MODEL_ID = "amazon/chronos-3-tiny"
MODEL_REVISION = "54f1ce6f9b179e4d276c025ba91ccb17c93df235"
QUANTILE_LEVELS = (0.1, 0.5, 0.9)


def validate_close_forecasts(values, horizon: int) -> list[float]:
    if len(values) != horizon:
        raise ValueError(f"Chronos-3 returned {len(values)} closes. Expected {horizon}.")
    result = [float(value) for value in values]
    for index, value in enumerate(result):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"Chronos-3 returned an invalid close at forecast step {index}: {value}"
            )
    return result


def validate_quantile_forecasts(predictions, horizon: int) -> dict[str, list[float]]:
    if not hasattr(predictions, "columns"):
        raise ValueError("Chronos-3 returned no quantile table")
    result = {}
    for level in QUANTILE_LEVELS:
        name = str(level)
        if name not in predictions.columns:
            raise ValueError(f"Chronos-3 returned no {name} quantile column")
        result[name] = validate_close_forecasts(predictions[name].tolist(), horizon)
    return result


class Chronos3Forecaster:
    model_key = "chronos3"
    quantile_levels = QUANTILE_LEVELS
    tokenizer_id = "not_applicable"
    tokenizer_revision = "not_applicable"
    temperature = None
    top_p = None
    sample_count = 1

    def __init__(self, pipeline, *, model_id: str, model_revision: str, device: str):
        self.pipeline = pipeline
        self.model_id = model_id
        self.model_revision = model_revision
        self.device = device
        try:
            self.package_version = version("chronos-forecasting")
        except PackageNotFoundError:
            self.package_version = "unknown"

    def __call__(
        self,
        candles,
        *,
        context_start: int,
        context_end: int,
        horizon: int,
        seed: int,
        x_timestamps=None,
        y_timestamps=None,
    ) -> list[float]:
        return self.predict_distribution(
            candles,
            context_start=context_start,
            context_end=context_end,
            horizon=horizon,
            seed=seed,
            x_timestamps=x_timestamps,
            y_timestamps=y_timestamps,
        )["0.5"]

    def predict_distribution(
        self,
        candles,
        *,
        context_start: int,
        context_end: int,
        horizon: int,
        seed: int,
        x_timestamps=None,
        y_timestamps=None,
    ) -> dict[str, list[float]]:
        import pandas as pd

        context = candles[context_start:context_end]
        if x_timestamps is None:
            x_timestamps = pd.date_range(
                start=datetime(2025, 1, 1), periods=len(context), freq="h"
            )
        if len(x_timestamps) != len(context):
            raise ValueError("Chronos-3 context timestamps must match the context length")
        context_df = pd.DataFrame(
            {
                "item_id": ["kronos-lab-path"] * len(context),
                "timestamp": list(x_timestamps),
                "target": [candle.close for candle in context],
            }
        )
        predictions = self.pipeline.predict_df(
            context_df,
            prediction_length=horizon,
            quantile_levels=list(QUANTILE_LEVELS),
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
        )
        if not hasattr(predictions, "columns") or "predictions" not in predictions.columns:
            raise ValueError("Chronos-3 returned no prediction column")
        if "item_id" in predictions.columns:
            predictions = predictions.loc[predictions["item_id"] == "kronos-lab-path"]
        return validate_quantile_forecasts(predictions, horizon)


def load_chronos3(
    *, model_id: str = MODEL_ID, model_revision: str = MODEL_REVISION, device: str = "auto"
) -> Chronos3Forecaster:
    """Load a fixed Chronos-3 checkpoint with the optional forecasting extra."""
    if re.fullmatch(r"[0-9a-f]{40}", model_revision) is None:
        raise ValueError("Chronos-3 model revision must be a full 40-character commit ID")
    try:
        import torch
        from chronos import Chronos3Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Install the Chronos-3 dependencies with: "
            "python -m pip install -e '.[chronos3,test]'"
        ) from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "mps":
        raise RuntimeError("Chronos-3 MPS support is not verified; select cpu or cuda:0")
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        device = "cuda"

    pipeline = Chronos3Pipeline.from_pretrained(
        model_id, revision=model_revision, device_map=device
    )
    model = getattr(pipeline, "model", None)
    if model is not None and hasattr(model, "eval"):
        model.eval()
    forecaster = Chronos3Forecaster(
        pipeline, model_id=model_id, model_revision=model_revision, device=device
    )
    forecaster.torch_version = torch.__version__
    forecaster.source_revision = forecaster.package_version
    return forecaster
