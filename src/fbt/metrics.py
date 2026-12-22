"""Performance and risk metrics on daily returns (fraction of capital)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def sharpe(r: pd.Series) -> float:
    r = pd.Series(r).dropna()
    sd = r.std()
    return float(np.sqrt(TRADING_DAYS) * r.mean() / sd) if sd > 0 else 0.0


def sortino(r: pd.Series) -> float:
    r = pd.Series(r).dropna()
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean())
    return float(np.sqrt(TRADING_DAYS) * r.mean() / downside) if downside > 0 else 0.0


def drawdown(r: pd.Series) -> pd.Series:
    """Drawdown of cumulative (non-compounded) P&L, in fraction of capital."""
    eq = pd.Series(r).fillna(0).cumsum()
    return eq - eq.cummax()


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def var_historical(r: pd.Series, level: float = 0.95) -> float:
    """One-day historical VaR, reported as a positive loss."""
    return float(-np.percentile(pd.Series(r).dropna(), 100 * (1 - level)))


def var_parametric(r: pd.Series, level: float = 0.95) -> float:
    r = pd.Series(r).dropna()
    return float(-(r.mean() + stats.norm.ppf(1 - level) * r.std()))


def cvar_historical(r: pd.Series, level: float = 0.95) -> float:
    r = pd.Series(r).dropna()
    cutoff = np.percentile(r, 100 * (1 - level))
    return float(-r[r <= cutoff].mean())


def summary(r: pd.Series, gross: pd.Series | None = None, traded: pd.Series | None = None) -> dict:
    r = pd.Series(r).dropna()
    years = len(r) / TRADING_DAYS
    ann_ret = r.mean() * TRADING_DAYS
    mdd = max_drawdown(r)
    out = {
        "years": round(years, 2),
        "ann_return_pct": 100 * ann_ret,
        "ann_vol_pct": 100 * r.std() * np.sqrt(TRADING_DAYS),
        "sharpe": sharpe(r),
        "sortino": sortino(r),
        "max_drawdown_pct": 100 * mdd,
        "calmar": float(ann_ret / -mdd) if mdd < 0 else float("nan"),
        "var95_hist_pct": 100 * var_historical(r),
        "var95_param_pct": 100 * var_parametric(r),
        "cvar95_hist_pct": 100 * cvar_historical(r),
        "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)),
        "hit_rate_pct": 100 * float((r[r != 0] > 0).mean()) if (r != 0).any() else 0.0,
    }
    if gross is not None:
        out["gross_sharpe"] = sharpe(gross)
        out["cost_drag_pct_per_year"] = 100 * (pd.Series(gross).mean() - r.mean()) * TRADING_DAYS
    if traded is not None:
        out["contracts_traded_per_year"] = float(pd.Series(traded).sum() / years)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}
