"""Strict, dependency-light CSV loading for historical OHLCV panel evaluation."""
from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .data import Candle, validate_candle


@dataclass(frozen=True)
class DailySeries:
    ticker: str
    dates: tuple[date, ...]
    candles: tuple[Candle, ...]
    source_path: Path


def load_daily_panel(data_dir: str | Path, tickers: list[str] | None = None) -> dict[str, DailySeries]:
    """Load ticker CSVs and retain only shared dates. Never forward-fill market observations."""
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"OHLCV data directory does not exist: {root}")
    requested = sorted({str(t).strip().upper() for t in tickers}) if tickers else None
    candidates = [path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".csv"]
    files = {}
    for path in candidates:
        ticker = path.stem.upper()
        if ticker in files:
            raise ValueError(f"Duplicate ticker CSV files for {ticker}: {files[ticker].name}, {path.name}")
        files[ticker] = path
    files = {ticker: path for ticker, path in files.items() if ticker not in {"VIX", "^VIX"}}
    if requested is not None:
        missing = sorted(set(requested) - files.keys())
        if missing:
            raise FileNotFoundError(f"No CSV files for requested ticker(s): {', '.join(missing)}")
        files = {ticker: files[ticker] for ticker in requested}
    if not files:
        raise ValueError("No equity CSV files found")

    loaded = {ticker: _load_one(ticker, path) for ticker, path in sorted(files.items())}
    shared_dates = set.intersection(*(set(series.dates) for series in loaded.values()))
    if not shared_dates:
        raise ValueError("Selected tickers have no shared trading dates")
    dates = tuple(sorted(shared_dates))
    panel = {}
    for ticker, series in loaded.items():
        by_date = {day: candle for day, candle in zip(series.dates, series.candles)}
        panel[ticker] = DailySeries(
            ticker=ticker,
            dates=dates,
            candles=tuple(by_date[day] for day in dates),
            source_path=series.source_path,
        )
    return panel


def _load_one(ticker: str, path: Path) -> DailySeries:
    required = {"date", "open", "high", "low", "close", "volume"}
    dates: list[date] = []
    candles: list[Candle] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name}: CSV has no header")
        columns = {name.strip().lower(): name for name in reader.fieldnames if name}
        missing = sorted(required - columns.keys())
        if missing:
            raise ValueError(f"{path.name}: missing required column(s): {', '.join(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                day = date.fromisoformat(row[columns["date"]].strip()[:10])
                values = {
                    key: float(row[columns[key]])
                    for key in ("open", "high", "low", "close", "volume")
                }
            except (AttributeError, TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid date or numeric value") from exc
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{path.name}:{line_number}: values must be finite")
            if values["volume"] < 0:
                raise ValueError(f"{path.name}:{line_number}: volume must be nonnegative")
            candle = Candle(
                timestamp=day.toordinal(),
                open=values["open"],
                high=values["high"],
                low=values["low"],
                close=values["close"],
                volume=values["volume"],
            )
            try:
                validate_candle(candle)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
            if dates and day <= dates[-1]:
                reason = "duplicate" if day == dates[-1] else "out-of-order"
                raise ValueError(f"{path.name}:{line_number}: {reason} date {day.isoformat()}")
            dates.append(day)
            candles.append(candle)
    if len(dates) < 2:
        raise ValueError(f"{path.name}: at least two valid rows are required")
    return DailySeries(ticker, tuple(dates), tuple(candles), path)


def panel_fingerprint(panel: dict[str, DailySeries]) -> str:
    """Hash source files in stable ticker order without copying their data into the result."""
    digest = hashlib.sha256()
    for ticker, series in sorted(panel.items()):
        digest.update(ticker.encode("utf-8"))
        digest.update(b"\0")
        digest.update(Path(series.source_path).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
