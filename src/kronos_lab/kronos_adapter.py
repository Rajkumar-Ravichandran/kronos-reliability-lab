"""Optional adapter for the official Kronos implementation and public checkpoints."""
from __future__ import annotations

import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def validate_close_forecasts(values, horizon: int) -> list[float]:
    if len(values) != horizon:
        raise ValueError(f"Kronos returned {len(values)} closes. Expected {horizon}.")
    result = [float(value) for value in values]
    for index, value in enumerate(result):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Kronos returned an invalid close at forecast step {index}: {value}")
    return result


class KronosForecaster:
    def __init__(self, predictor, *, model_id: str, model_revision: str, tokenizer_id: str, tokenizer_revision: str, device: str):
        self.predictor = predictor
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_id = tokenizer_id
        self.tokenizer_revision = tokenizer_revision
        self.device = device
        self.temperature = 0.6
        self.top_p = 0.9
        self.sample_count = 10
        self.source_revision = "unknown"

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
        import pandas as pd
        import torch

        if x_timestamps is None or y_timestamps is None:
            start = datetime(2025, 1, 1)
            timestamps = pd.date_range(start=start, periods=len(candles), freq="h")
            x_timestamps = timestamps[context_start:context_end]
            y_timestamps = timestamps[context_end : context_end + horizon]
        context = candles[context_start:context_end]
        x_df = pd.DataFrame(
            [{"open": c.open, "high": c.high, "low": c.low, "close": c.close, "volume": c.volume} for c in context]
        )
        cpu_rng_state = torch.random.get_rng_state()
        mps_rng_state = torch.mps.get_rng_state() if self.device.startswith("mps") else None
        cuda_rng_state = torch.cuda.get_rng_state(self.device) if self.device.startswith("cuda") else None
        try:
            torch.manual_seed(seed)
            if mps_rng_state is not None:
                torch.mps.manual_seed(seed)
            if cuda_rng_state is not None:
                torch.cuda.manual_seed(seed)
            pred = self.predictor.predict(
                df=x_df,
                x_timestamp=pd.Series(x_timestamps),
                y_timestamp=pd.Series(y_timestamps),
                pred_len=horizon,
                T=self.temperature,
                top_p=self.top_p,
                sample_count=self.sample_count,
                verbose=False,
            )
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if mps_rng_state is not None:
                torch.mps.set_rng_state(mps_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, self.device)
        return validate_close_forecasts(pred["close"].tolist(), horizon)


def load_kronos(
    *, upstream_dir: str | Path, model_id: str, model_revision: str, tokenizer_id: str, tokenizer_revision: str, device: str = "auto"
) -> KronosForecaster:
    """Load upstream classes and explicitly requested public checkpoints."""
    root = Path(upstream_dir).expanduser().resolve()
    if not (root / "model" / "kronos.py").is_file():
        raise FileNotFoundError(f"No official Kronos source found under {root}")
    sys.path.insert(0, str(root))
    try:
        from model import Kronos, KronosPredictor, KronosTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the optional Kronos dependencies before model evaluation") from exc

    import torch

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("mps") and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision)
    model = Kronos.from_pretrained(model_id, revision=model_revision)
    model.eval()
    tokenizer.eval()
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=2048)
    forecaster = KronosForecaster(predictor, model_id=model_id, model_revision=model_revision, tokenizer_id=tokenizer_id, tokenizer_revision=tokenizer_revision, device=device)
    forecaster.torch_version = torch.__version__
    forecaster.torch_version = torch.__version__
    try:
        forecaster.source_revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return forecaster
