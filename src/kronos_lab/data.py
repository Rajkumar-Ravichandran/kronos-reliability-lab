"""Controlled OHLCV path generation with documented stochastic processes."""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    drift: float = 0.0
    volatility: float = 0.01
    volatility_change_at: int | None = None
    volatility_after: float | None = None
    shock_distribution: str = "gaussian"


@dataclass(frozen=True)
class Candle:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def generate_path(scenario: Scenario, *, seed: int, length: int, start: float = 100.0) -> list[Candle]:
    if not isinstance(length, int) or isinstance(length, bool) or length < 2:
        raise ValueError("length must be an integer >= 2")
    if not math.isfinite(start) or start <= 0:
        raise ValueError("start must be finite and positive")
    if not math.isfinite(scenario.drift) or not math.isfinite(scenario.volatility) or scenario.volatility <= 0:
        raise ValueError("drift must be finite and volatility must be finite and positive")
    if scenario.volatility_change_at is not None and (
        not isinstance(scenario.volatility_change_at, int)
        or not 0 < scenario.volatility_change_at < length
    ):
        raise ValueError("volatility_change_at must be an integer inside the path")
    if scenario.volatility_after is not None and (
        not math.isfinite(scenario.volatility_after) or scenario.volatility_after <= 0
    ):
        raise ValueError("volatility_after must be finite and positive")
    if scenario.shock_distribution not in {"gaussian", "student_t_df3"}:
        raise ValueError("shock_distribution must be gaussian or student_t_df3")
    if (scenario.volatility_change_at is None) != (scenario.volatility_after is None):
        raise ValueError("volatility_change_at and volatility_after must be set together")

    rng = random.Random(seed)
    candles: list[Candle] = []
    previous = start
    for t in range(length):
        sigma = scenario.volatility
        if scenario.volatility_change_at is not None and t >= scenario.volatility_change_at:
            sigma = scenario.volatility_after
        if scenario.shock_distribution == "student_t_df3":
            chi_square = rng.gammavariate(1.5, 2.0)
            unit_shock = rng.gauss(0.0, 1.0) / math.sqrt(chi_square / 3.0) / math.sqrt(3.0)
            shock = sigma * unit_shock
        else:
            shock = rng.gauss(0.0, sigma)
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
    if not isinstance(c.timestamp, int) or any(
        not math.isfinite(v) for k, v in values.items() if k != "timestamp"
    ):
        raise ValueError("candle values must be finite and timestamp must be an integer")
    if min(c.open, c.high, c.low, c.close) <= 0 or c.volume < 0:
        raise ValueError("prices must be positive and volume must be nonnegative")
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
