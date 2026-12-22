"""Daily futures backtester with realistic execution assumptions.

Timeline for each day t (all prices from the back-adjusted continuous series):

    close[t-1]  -> forecast known, target position decided
    open[t]     -> trade to target; pay fees + slippage; on roll days also
                   pay for closing the old contract and opening the new one
    close[t]    -> mark to market

P&L[t] = pos_old * (open[t] - close[t-1]) * mult      # overnight, old position
       + pos_new * (close[t] - open[t])   * mult      # intraday, new position
       - costs[t]

Capital is fixed (no compounding) so daily returns = P&L / capital and the
risk taken stays constant through time. This keeps Sharpe comparable across
the sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .contracts import ContractSpec
from .signals import price_vol


@dataclass
class CostModel:
    fee_per_side: float | None = None    # None -> use the contract spec's fee
    slippage_ticks: float = 1.0          # ticks lost per contract per side

    def per_contract(self, spec: ContractSpec) -> float:
        fee = spec.fee_per_side if self.fee_per_side is None else self.fee_per_side
        return fee + self.slippage_ticks * spec.tick_value


@dataclass
class BacktestConfig:
    capital: float = 250_000.0
    vol_target: float = 0.10          # annualised, for this instrument's risk slice
    risk_weight: float = 1.0          # share of the vol target given to this market
    vol_span: int = 36
    buffer: float = 0.25              # no-trade zone: skip trades smaller than this
                                       # fraction of the "average" position
    costs: CostModel = field(default_factory=CostModel)


@dataclass
class BacktestResult:
    daily: pd.DataFrame               # per-day positions, pnl, costs, returns
    config: BacktestConfig
    spec: ContractSpec

    @property
    def returns(self) -> pd.Series:
        return self.daily["ret"]

    @property
    def gross_returns(self) -> pd.Series:
        return self.daily["gross_ret"]


def target_positions(cont: pd.DataFrame, forecast: pd.Series, spec: ContractSpec,
                     cfg: BacktestConfig) -> tuple[pd.Series, pd.Series]:
    """Contracts we want to hold after the next open, decided at today's close."""
    ann_dollar_vol = price_vol(cont["close"], cfg.vol_span) * spec.multiplier * np.sqrt(252)
    avg_position = cfg.capital * cfg.vol_target * cfg.risk_weight / ann_dollar_vol
    return (forecast / 10.0) * avg_position, avg_position


def run_backtest(cont: pd.DataFrame, forecast: pd.Series, spec: ContractSpec,
                 cfg: BacktestConfig | None = None) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    forecast = forecast.reindex(cont.index)
    ideal, avg_pos = target_positions(cont, forecast, spec, cfg)
    ideal = ideal.fillna(0.0).to_numpy()
    avg_pos = avg_pos.fillna(0.0).to_numpy()

    o = cont["open"].to_numpy(float)
    c = cont["close"].to_numpy(float)
    roll = cont["roll"].to_numpy(bool) if "roll" in cont else np.zeros(len(cont), bool)
    n = len(cont)
    pos = np.zeros(n)          # contracts held at close of day t
    traded = np.zeros(n)       # contracts transacted at open of day t
    gross = np.zeros(n)
    cost = np.zeros(n)
    per_contract_cost = cfg.costs.per_contract(spec)
    m = spec.multiplier

    for t in range(1, n):
        prev = pos[t - 1]
        want = ideal[t - 1]                      # decided at yesterday's close
        new = prev
        # buffering: only trade if we are far enough from the ideal position
        if abs(want - prev) > cfg.buffer * max(avg_pos[t - 1], 1e-9):
            new = float(np.round(want))
        if roll[t]:
            # close |prev| in the old contract and open |new| in the new one
            traded[t] = abs(prev) + abs(new)
        else:
            traded[t] = abs(new - prev)
        gross[t] = (prev * (o[t] - c[t - 1]) + new * (c[t] - o[t])) * m
        cost[t] = traded[t] * per_contract_cost
        pos[t] = new

    daily = pd.DataFrame(
        {
            "contract": cont["contract"] if "contract" in cont else "",
            "close": c,
            "forecast": forecast.to_numpy(),
            "position": pos,
            "traded": traded,
            "gross_pnl": gross,
            "costs": cost,
            "pnl": gross - cost,
        },
        index=cont.index,
    )
    daily["gross_ret"] = daily["gross_pnl"] / cfg.capital
    daily["ret"] = daily["pnl"] / cfg.capital
    return BacktestResult(daily=daily, config=cfg, spec=spec)


def combine(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Sum per-market P&L into a portfolio (all markets share the same capital)."""
    frames = {k: r.daily[["gross_pnl", "costs", "pnl"]] for k, r in results.items()}
    capital = next(iter(results.values())).config.capital
    port = sum(f.reindex(sorted(set().union(*[x.index for x in frames.values()]))).fillna(0.0)
               for f in frames.values())
    port["gross_ret"] = port["gross_pnl"] / capital
    port["ret"] = port["pnl"] / capital
    return port
