"""Robustness and overfitting checks.

* parameter-stability (plateau) view of the optimisation grid
* Monte Carlo drawdown via stationary block bootstrap
* White's Reality Check for data-mining bias across all tested parameter sets
* Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import TRADING_DAYS, sharpe


# ---------------------------------------------------------------------------
# Parameter stability
# ---------------------------------------------------------------------------
def sharpe_grid(rets: pd.DataFrame) -> pd.DataFrame:
    """Sharpe per (fast, slow_multiple) laid out as a matrix for a heatmap."""
    rows = []
    for (fast, slow), r in rets.items():
        rows.append({"fast": fast, "slow_mult": slow // fast, "sharpe": sharpe(r)})
    return pd.DataFrame(rows).pivot(index="fast", columns="slow_mult", values="sharpe")


def plateau_scores(grid: pd.DataFrame) -> pd.DataFrame:
    """Average Sharpe over each cell and its immediate neighbours.

    A parameter set that is only good on its own (a spike) is likely fitted to
    noise. One whose neighbours are also good (a plateau) is more trustworthy.
    """
    g = grid.to_numpy()
    out = np.full_like(g, np.nan, dtype=float)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            out[i, j] = np.nanmean(g[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2])
    return pd.DataFrame(out, index=grid.index, columns=grid.columns)


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------
def stationary_bootstrap_indices(n: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap: random-length blocks keep
    the short-term autocorrelation and volatility clustering of returns."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1.0 / mean_block
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def monte_carlo_drawdowns(r: pd.Series, n_sims: int = 2000, mean_block: int = 20,
                          seed: int = 7) -> pd.DataFrame:
    """Resample the return path many times; record max drawdown, return, Sharpe."""
    x = pd.Series(r).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty((n_sims, 3))
    for s in range(n_sims):
        path = x[stationary_bootstrap_indices(len(x), mean_block, rng)]
        eq = np.cumsum(path)
        out[s] = [
            (eq - np.maximum.accumulate(eq)).min(),
            path.mean() * TRADING_DAYS,
            np.sqrt(TRADING_DAYS) * path.mean() / path.std() if path.std() > 0 else 0.0,
        ]
    return pd.DataFrame(out, columns=["max_drawdown", "ann_return", "sharpe"])


# ---------------------------------------------------------------------------
# Data-mining bias
# ---------------------------------------------------------------------------
def whites_reality_check(rets: pd.DataFrame, n_boot: int = 1000, mean_block: int = 20,
                         seed: int = 11) -> dict:
    """White (2000) Reality Check: is the *best* of K tested strategies better
    than zero after accounting for having searched over all K?

    H0: no strategy has a positive expected return. The statistic is the max
    over strategies of sqrt(T) * mean return; its null distribution comes from
    bootstrapping the demeaned returns. A small p-value means the best result
    is unlikely to be pure luck of the search.
    """
    x = rets.dropna().to_numpy()
    T = len(x)
    means = x.mean(axis=0)
    stat = np.sqrt(T) * means.max()
    rng = np.random.default_rng(seed)
    demeaned = x - means
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(T, mean_block, rng)
        boot[b] = np.sqrt(T) * demeaned[idx].mean(axis=0).max()
    return {"statistic": float(stat), "p_value": float((boot >= stat).mean()),
            "n_strategies": int(x.shape[1]), "best": str(rets.columns[int(means.argmax())])}


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpes: pd.Series | None = None) -> dict:
    """Probability that the true Sharpe is above zero after correcting for the
    number of trials, non-normal returns and sample length.

    Uses daily (non-annualised) Sharpe ratios internally, per the paper.
    """
    x = pd.Series(r).dropna()
    T = len(x)
    sr = x.mean() / x.std()
    skew, kurt = stats.skew(x), stats.kurtosis(x, fisher=False)
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var_sr = float(np.var(np.asarray(trial_sharpes) / np.sqrt(TRADING_DAYS), ddof=1))
    else:
        var_sr = (1 - skew * sr + (kurt - 1) / 4 * sr**2) / (T - 1)
    gamma = 0.5772156649
    n = max(n_trials, 2)
    sr0 = np.sqrt(var_sr) * ((1 - gamma) * stats.norm.ppf(1 - 1 / n)
                             + gamma * stats.norm.ppf(1 - 1 / (n * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return {"sharpe_annual": float(sr * np.sqrt(TRADING_DAYS)),
            "sharpe_hurdle_annual": float(sr0 * np.sqrt(TRADING_DAYS)),
            "deflated_sharpe_prob": float(stats.norm.cdf(z)), "n_trials": n}
