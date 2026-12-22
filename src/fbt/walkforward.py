"""Parameter grids and rolling walk-forward optimisation.

Walk-forward: for each fold, pick the parameter set with the best Sharpe on
the training window only, then trade it on the following, unseen test window.
The out-of-sample (OOS) test windows are stitched together into one forecast
and backtested once, so the cost of switching parameters is included.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import pandas as pd

from .backtest import BacktestConfig, run_backtest
from .contracts import ContractSpec
from .metrics import sharpe
from .signals import ewmac_forecast

DEFAULT_FAST = (4, 8, 16, 32, 64)
DEFAULT_SLOW_MULT = (2, 4, 8)


def param_grid(fast=DEFAULT_FAST, slow_mult=DEFAULT_SLOW_MULT) -> list[tuple[int, int]]:
    return [(int(f), int(f * m)) for f, m in product(fast, slow_mult)]


def grid_returns(cont: pd.DataFrame, spec: ContractSpec, cfg: BacktestConfig,
                 grid: list[tuple[int, int]]) -> tuple[pd.DataFrame, dict]:
    """Net daily returns (columns = parameter sets) and their forecasts."""
    rets, fcs = {}, {}
    for fast, slow in grid:
        fc = ewmac_forecast(cont["close"], fast, slow, cfg.vol_span)
        fcs[(fast, slow)] = fc
        rets[(fast, slow)] = run_backtest(cont, fc, spec, cfg).returns
    return pd.DataFrame(rets), fcs


@dataclass
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    chosen: tuple[int, int]
    train_sharpe: float
    test_sharpe: float


def walk_forward(cont: pd.DataFrame, spec: ContractSpec, cfg: BacktestConfig,
                 grid: list[tuple[int, int]] | None = None, train_years: int = 4,
                 test_years: int = 1, anchored: bool = False):
    """Return (folds, stitched OOS backtest result, grid returns)."""
    grid = grid or param_grid()
    rets, fcs = grid_returns(cont, spec, cfg, grid)
    # skip the warm-up period where forecasts are not yet defined
    first_valid = max(fc.first_valid_index() for fc in fcs.values())
    years = sorted({d.year for d in cont.index if d >= first_valid})
    folds: list[Fold] = []
    stitched = pd.Series(0.0, index=cont.index)
    for i in range(train_years, len(years), test_years):
        tr_years = years[:i] if anchored else years[i - train_years:i]
        te_years = years[i:i + test_years]
        tr = rets[rets.index.year.isin(tr_years) & (rets.index >= first_valid)]
        te_mask = cont.index.year.isin(te_years)
        scores = tr.apply(sharpe)
        best = scores.idxmax()
        stitched[te_mask] = fcs[best][te_mask]
        folds.append(Fold(tr.index[0], tr.index[-1], cont.index[te_mask][0], cont.index[te_mask][-1],
                          best, float(scores.max()), sharpe(rets.loc[te_mask, best])))
    oos_start = folds[0].test_start
    stitched[cont.index < oos_start] = 0.0
    oos = run_backtest(cont, stitched, spec, cfg)
    oos.daily = oos.daily[oos.daily.index >= oos_start]
    return folds, oos, rets


def folds_table(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame(
        [{
            "test_year": f.test_start.year,
            "train": f"{f.train_start.date()} to {f.train_end.date()}",
            "chosen_fast_slow": f"{f.chosen[0]}/{f.chosen[1]}",
            "train_sharpe": round(f.train_sharpe, 2),
            "test_sharpe": round(f.test_sharpe, 2),
        } for f in folds]
    )
