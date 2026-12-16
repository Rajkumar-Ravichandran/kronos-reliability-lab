"""Controlled OHLCV path generation with explicit data-generating processes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random


@dataclass(frozen=True)
class Scenario:
    name: str
    drift: float = 0.0
    volatility: float = 0.01
    volatility_change_at: int | None = None
    volatility_after: float | None = None
    heavy_tail: bool = False


@dataclass(frozen=True)
class Candle:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def generate_path(scenario: Scenario, *, seed: int, length: int, start: float = 100.0) -> list[Candle]:
    if length < 2 or not math.isfinite(start) or start <= 0:
        raise ValueError("length must be >= 2 and start must be finite and positive")
    if not math.isfinite(scenario.drift) or scenario.volatility <= 0:
        raise ValueError("drift must be finite and volatility must be positive")
    if scenario.volatility_change_at is not None and not 0 < scenario.volatility_change_at < length:
        raise ValueError("volatility_change_at must be inside the path")
    if scenario.volatility_after is not None and scenario.volatility_after <= 0:
        raise ValueError("volatility_after must be positive")
    rng = random.Random(seed)
    candles: list[Candle] = []
    previous = start
    for t in range(length):
        sigma = scenario.volatility
        if scenario.volatility_change_at is not None and t >= scenario.volatility_change_at:
            sigma = scenario.volatility_after or sigma
        shock = rng.gauss(0.0, sigma)
        if scenario.heavy_tail:
            shock *= 1.0 if rng.random() > 0.04 else 5.0
        close = previous * math.exp(scenario.drift + shock)
        open_price = previous
        spread = abs(rng.gauss(0.0, sigma * 0.35))
        high = max(open_price, close) * math.exp(spread)
        low = min(open_price, close) * math.exp(-spread)
        volume = math.exp(rng.gauss(10.0, 0.7))
        candle = Candle(t, open_price, high, low, close, volume)
        validate_candle(candle)
        candles.append(candle)
        previous = close
    return candles


def validate_candle(c: Candle) -> None:
    values = asdict(c)
    if not isinstance(c.timestamp, int) or any(not math.isfinite(v) for k, v in values.items() if k != "timestamp"):
        raise ValueError("candle values must be finite and timestamp must be an integer")
    if min(c.open, c.high, c.low, c.close, c.volume) <= 0:
        raise ValueError("prices and volume must be positive")
    if c.low > min(c.open, c.close) or c.high < max(c.open, c.close):
        raise ValueError("candle high/low do not contain open and close")


def transform_prices(candles: list[Candle], *, scale: float = 1.0, shift: float = 0.0) -> list[Candle]:
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(shift):
        raise ValueError("scale must be positive and both transform values must be finite")
    result = []
    for c in candles:
        prices = [p * scale + shift for p in (c.open, c.high, c.low, c.close)]
        transformed = Candle(c.timestamp, *prices, c.volume)
        validate_candle(transformed)
        result.append(transformed)
    return result
