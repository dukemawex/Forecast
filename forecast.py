"""Forecast: a multi-method time-series forecasting benchmark.

Loads a univariate series from CSV, evaluates candidate forecasters on a
rolling hold-out, and reports which method actually wins — instead of
assuming one does. Pure stdlib.

Methods: naive (last value), drift, moving average, Holt's smoothing,
seasonal naive.

CLI:
    python forecast.py data/sample_series.csv --horizon 4 --season 7
"""
from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass
from typing import Callable

__all__ = ["load_series", "evaluate", "forecast_all"]


def load_series(path: str, column: str | None = None) -> list[float]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("empty CSV")
        key = column or next(
            (c for c in reader.fieldnames
             if c.strip().lower() in ("value", "y", "series", "v")),
            reader.fieldnames[0])
        return [float(row[key]) for row in reader]


def naive(hist: list[float], h: int) -> list[float]:
    return [hist[-1]] * h


def drift(hist: list[float], h: int) -> list[float]:
    slope = (hist[-1] - hist[0]) / max(len(hist) - 1, 1)
    return [hist[-1] + slope * i for i in range(1, h + 1)]


def moving_average(hist: list[float], h: int, window: int = 5) -> list[float]:
    ma = statistics.fmean(hist[-window:])
    return [ma] * h


def holt(hist: list[float], h: int, alpha: float = 0.5, beta: float = 0.1) -> list[float]:
    if len(hist) < 2:
        return naive(hist, h)
    level, trend = hist[0], hist[1] - hist[0]
    for t in range(1, len(hist)):
        pred = level + trend
        prev = level
        level = alpha * hist[t] + (1 - alpha) * pred
        trend = beta * (level - prev) + (1 - beta) * trend
    return [level + i * trend for i in range(1, h + 1)]


def seasonal_naive(hist: list[float], h: int, season: int) -> list[float]:
    if season < 1 or len(hist) < season:
        return naive(hist, h)
    return [hist[-season + ((i - 1) % season)] for i in range(1, h + 1)]


METHODS: dict[str, Callable] = {
    "naive": naive,
    "drift": drift,
    "moving_average": moving_average,
    "holt": holt,
}


@dataclass
class Score:
    method: str
    mae: float
    rmse: float


def evaluate(series: list[float], horizon: int, season: int | None = None,
             holdout: int | None = None) -> list[Score]:
    """Rolling-origin evaluation: hide the last \`holdout\` points, forecast them."""
    if len(series) < 8:
        raise ValueError("need at least 8 observations")
    holdout = holdout or max(len(series) // 5, horizon)
    if len(series) - holdout < 4:
        raise ValueError("holdout too large for series length")
    train, test = series[:-holdout], series[-holdout:]

    candidates = dict(METHODS)
    if season:
        candidates["seasonal_naive"] = (
            lambda hist, h, s=season: seasonal_naive(hist, h, s)
        )

    scores = []
    for name, fn in candidates.items():
        errs = []
        for i, actual in enumerate(test):
            hist = series[: len(train) + i]
            preds = fn(hist, horizon)
            errs.append(preds[0] - actual)
        scores.append(Score(
            name,
            statistics.fmean(abs(e) for e in errs),
            (statistics.fmean(e * e for e in errs)) ** 0.5,
        ))
    return sorted(scores, key=lambda s: s.mae)


def forecast_all(series: list[float], horizon: int, season: int | None = None) -> dict:
    """Fit every method on the full series; return their horizon forecasts."""
    out = {name: fn(series, horizon) for name, fn in METHODS.items()}
    if season:
        out["seasonal_naive"] = seasonal_naive(series, horizon, season)
    return out


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Multi-method forecasting benchmark")
    ap.add_argument("csv")
    ap.add_argument("--column", default=None)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--season", type=int, default=None)
    args = ap.parse_args()

    series = load_series(args.csv, args.column)
    scores = evaluate(series, args.horizon, args.season)
    print(f"rolling hold-out evaluation (n={len(series)}):")
    for s in scores:
        print(f"  {s.method:16s} MAE={s.mae:8.3f}  RMSE={s.rmse:8.3f}")
    print(f"\nbest method: {scores[0].method}")
    print("\nforecasts from all methods:")
    for name, preds in forecast_all(series, args.horizon, args.season).items():
        print(f"  {name:16s} " + "  ".join(f"{p:8.2f}" for p in preds))


if __name__ == "__main__":
    main()
