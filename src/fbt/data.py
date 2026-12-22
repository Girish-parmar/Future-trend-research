"""Data loading, contract-roll handling and a synthetic data generator.

Two input formats are supported:

1. Contract-level (preferred, what Databento / IB / most vendors export):
   columns ``date, contract, expiry, open, high, low, close, volume``.
   We build a continuous series ourselves: roll ``roll_days_before_expiry``
   business days before expiry and back-adjust (additive / "Panama"), so that
   point differences in the continuous series equal real P&L in each contract.

2. Already-continuous front-month series (e.g. Yahoo ``ES=F``): columns
   ``date, open, high, low, close, volume``. Roll gaps are NOT removed in this
   case - see the README limitations section.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import ContractSpec

PRICE_COLS = ["open", "high", "low", "close"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_contracts_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date", "expiry"])
    required = {"date", "contract", "expiry", *PRICE_COLS, "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return clean_contracts(df)


def load_continuous_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    df = df[PRICE_COLS + (["volume"] if "volume" in df else [])].dropna(subset=["close"])
    df["roll"] = False
    return df


def clean_contracts(df: pd.DataFrame) -> pd.DataFrame:
    """Basic hygiene: drop duplicates / bad rows and fix OHLC consistency."""
    df = df.dropna(subset=PRICE_COLS).drop_duplicates(["date", "contract"]).copy()
    df = df[(df[PRICE_COLS] > 0).all(axis=1)]
    # high must be the max and low the min of the bar
    df["high"] = df[PRICE_COLS].max(axis=1)
    df["low"] = df[PRICE_COLS].min(axis=1)
    return df.sort_values(["date", "expiry"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Roll handling
# ---------------------------------------------------------------------------
def roll_schedule(df: pd.DataFrame, roll_days_before_expiry: int) -> pd.Series:
    """Return, for each trading date, the contract we hold at that date's close.

    Rule: hold the nearest contract until ``roll_days_before_expiry`` trading
    days before its expiry, then switch to the next one. The rule only uses the
    calendar (known in advance), so it has no look-ahead.
    """
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    expiries = (
        df[["contract", "expiry"]].drop_duplicates().sort_values("expiry").reset_index(drop=True)
    )
    # last trading-day index on/before each expiry, minus the roll buffer
    last_idx = dates.searchsorted(expiries["expiry"].to_numpy(), side="right") - 1
    cutoffs = last_idx - roll_days_before_expiry
    pick = np.searchsorted(cutoffs, np.arange(len(dates)), side="left")
    held = [expiries["contract"].iat[k] if k < len(expiries) else None for k in pick]
    return pd.Series(held, index=dates, name="contract")


def build_continuous(df: pd.DataFrame, spec: ContractSpec) -> pd.DataFrame:
    """Back-adjusted (additive) continuous series with a ``roll`` flag.

    On a roll date we are in the old contract at the open and in the new one at
    the close. ``roll`` marks the day the switch happens so the backtester can
    charge the cost of the two extra trades (sell old, buy new) per contract.
    """
    sched = roll_schedule(df, spec.roll_days_before_expiry).dropna()
    px = df.set_index(["date", "contract"])[PRICE_COLS + ["volume"]]
    rows = []
    for d, c in sched.items():
        if (d, c) not in px.index:
            continue
        rows.append({"date": d, "contract": c, **px.loc[(d, c)].to_dict()})
    cont = pd.DataFrame(rows).set_index("date")

    # Additive back-adjustment. We switch contracts at the OPEN of the roll
    # day (same time the backtester trades), so the gap is measured between
    # the two contracts' opens on that day. Walking backwards, every older
    # price is shifted by the sum of later gaps. Result: the overnight move
    # into the roll day is the old contract's move, and the intraday move is
    # the new contract's move - exactly the P&L of a trader who rolls at the
    # open.
    cont["roll"] = cont["contract"] != cont["contract"].shift(1)
    cont.iloc[0, cont.columns.get_loc("roll")] = False
    adj = np.zeros(len(cont))
    offset = 0.0
    contracts = cont["contract"].to_numpy()
    for k in range(len(cont) - 1, 0, -1):
        adj[k] = offset
        if contracts[k] != contracts[k - 1]:
            d = cont.index[k]
            new_c, old_c = contracts[k], contracts[k - 1]
            if (d, old_c) in px.index:
                gap = px.loc[(d, new_c), "open"] - px.loc[(d, old_c), "open"]
            else:  # old contract has no bar that day: fall back to prior close gap
                prev = cont.index[k - 1]
                gap = (px.loc[(prev, new_c), "close"] - px.loc[(prev, old_c), "close"]
                       if (prev, new_c) in px.index else 0.0)
            offset += gap
    adj[0] = offset
    for col in PRICE_COLS:
        cont[col] = cont[col] + adj
    cont["adjustment"] = adj
    return cont


# ---------------------------------------------------------------------------
# Synthetic data (used for tests and when no market data is available)
# ---------------------------------------------------------------------------
def make_synthetic_contracts(
    spec: ContractSpec,
    start: str = "2010-01-01",
    end: str = "2025-12-31",
    start_price: float = 1500.0,
    annual_vol: float = 0.18,
    trend_strength: float = 0.0,
    carry_annual: float = 0.02,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate contract-level daily OHLCV with vol clustering and fat tails.

    ``trend_strength = 0`` gives a driftless random walk (no edge for any
    strategy - a "null" market). ``trend_strength > 0`` adds persistent
    regime drifts (a known edge for trend-following) - used as a known-answer
    test that the pipeline can find an edge when one exists.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # GARCH(1,1)-style daily variance with Student-t shocks
    daily_var = (annual_vol**2) / 252
    omega, alpha, beta = daily_var * 0.05, 0.08, 0.87
    shocks = rng.standard_t(df=5, size=n) / np.sqrt(5 / 3)
    var = np.empty(n)
    ret = np.empty(n)
    var[0] = daily_var
    # regime drift: Markov switching between up / flat / down
    regime = np.zeros(n)
    state = 0
    for t in range(n):
        if rng.random() < 1 / 120:      # average regime length ~ 6 months
            state = rng.choice([-1, 0, 1])
        regime[t] = state
    # in a trending regime the annual drift equals trend_strength x annual_vol
    drift = trend_strength * regime * annual_vol / 252
    for t in range(n):
        if t > 0:
            var[t] = omega + alpha * ret[t - 1] ** 2 + beta * var[t - 1]
        ret[t] = drift[t] + np.sqrt(var[t]) * shocks[t]
    spot = start_price * np.exp(np.cumsum(ret))

    # Listed contracts: expiry = 3rd Friday of each listed month
    months = pd.period_range(dates[0] - pd.DateOffset(months=1), dates[-1] + pd.DateOffset(months=7), freq="M")
    rows = []
    for m in months:
        if m.month not in spec.expiry_months:
            continue
        first = pd.Timestamp(m.start_time)
        fridays = pd.date_range(first, first + pd.offsets.MonthEnd(0), freq="W-FRI")
        expiry = fridays[2]
        listing = expiry - pd.DateOffset(months=7)
        mask = (dates >= listing) & (dates <= expiry)
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        tte = (expiry - dates[idx]).days / 365.25
        close = spot[idx] * np.exp(carry_annual * tte)
        intraday = np.sqrt(var[idx])
        gap = rng.normal(0, 0.25, len(idx)) * intraday
        prev_close = np.r_[close[0], close[:-1]]
        open_ = prev_close * np.exp(gap)
        hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.5, len(idx))) * intraday)
        lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.5, len(idx))) * intraday)
        days_left = (expiry - dates[idx]).days
        volume = (2e5 * np.exp(-np.maximum(days_left - 10, 0) / 40)).astype(int) + 100
        code = f"{spec.symbol}{'FGHJKMNQUVXZ'[m.month - 1]}{m.year % 100:02d}"
        tick = spec.tick_size
        for k, i in enumerate(idx):
            rows.append(
                {
                    "date": dates[i],
                    "contract": code,
                    "expiry": expiry,
                    "open": round(open_[k] / tick) * tick,
                    "high": round(hi[k] / tick) * tick,
                    "low": round(lo[k] / tick) * tick,
                    "close": round(close[k] / tick) * tick,
                    "volume": int(volume[k]),
                }
            )
    return clean_contracts(pd.DataFrame(rows))
