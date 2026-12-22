import numpy as np
import pandas as pd

from fbt.backtest import BacktestConfig, CostModel, run_backtest
from fbt.signals import ewmac_forecast


def test_zero_costs_means_net_equals_gross(cont, spec):
    cfg = BacktestConfig(costs=CostModel(fee_per_side=0.0, slippage_ticks=0.0))
    d = run_backtest(cont, ewmac_forecast(cont["close"], 16, 64), spec, cfg).daily
    np.testing.assert_allclose(d["pnl"], d["gross_pnl"])


def test_cost_per_contract(cont, spec):
    cfg = BacktestConfig(costs=CostModel(fee_per_side=1.0, slippage_ticks=2.0))
    d = run_backtest(cont, ewmac_forecast(cont["close"], 16, 64), spec, cfg).daily
    per_contract = 1.0 + 2.0 * spec.tick_value      # $1 fee + 2 ticks of $1.25
    np.testing.assert_allclose(d["costs"], d["traded"] * per_contract)


def test_roll_days_trade_both_legs(cont, spec):
    d = run_backtest(cont, pd.Series(10.0, index=cont.index), spec).daily
    prev = d["position"].shift(1)
    roll = cont["roll"].to_numpy()
    expected = (prev.abs() + d["position"].abs())[roll]
    np.testing.assert_allclose(d.loc[roll, "traded"], expected)


def test_long_only_constant_forecast_tracks_market(cont, spec):
    d = run_backtest(cont, pd.Series(10.0, index=cont.index), spec).daily
    held = d["position"] > 0
    assert held.mean() > 0.9
    assert np.corrcoef(d["gross_pnl"][held], cont["close"].diff()[held])[0, 1] > 0.8
