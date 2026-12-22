"""Trading signals. Every function here is causal: the value at date t uses
only data up to and including the close of date t. Trades happen at the next
open (see backtest.py). tests/test_lookahead.py checks this property."""
from __future__ import annotations

import numpy as np
import pandas as pd

FORECAST_CAP = 20.0      # forecasts live in [-20, 20]; 10 = "average" conviction


def price_vol(close: pd.Series, span: int = 36) -> pd.Series:
    """EWMA standard deviation of daily price changes, in price points."""
    return close.diff().ewm(span=span, min_periods=span).std()


def ewmac_forecast(close: pd.Series, fast: int, slow: int, vol_span: int = 36) -> pd.Series:
    """Exponentially weighted moving-average crossover (trend / time-series momentum).

    raw = (EWMA_fast - EWMA_slow) / price_vol. The raw value is rescaled so its
    long-run average absolute value is about 10, then capped at +/-20.
    The scale uses an *expanding* mean so it never peeks into the future.
    """
    if fast >= slow:
        raise ValueError("fast span must be shorter than slow span")
    raw = (close.ewm(span=fast, min_periods=fast).mean()
           - close.ewm(span=slow, min_periods=slow).mean()) / price_vol(close, vol_span)
    scale = 10.0 / raw.abs().expanding(min_periods=250).mean()
    return (raw * scale).clip(-FORECAST_CAP, FORECAST_CAP)


def zscore_reversion_forecast(close: pd.Series, lookback: int = 20, vol_span: int = 36) -> pd.Series:
    """Short-term mean reversion: fade the distance from a rolling mean."""
    z = (close - close.rolling(lookback).mean()) / (price_vol(close, vol_span) * np.sqrt(lookback))
    scale = 10.0 / z.abs().expanding(min_periods=250).mean()
    return (-z * scale).clip(-FORECAST_CAP, FORECAST_CAP)
