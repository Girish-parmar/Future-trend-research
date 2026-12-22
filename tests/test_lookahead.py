"""Look-ahead bias checks: changing the future must not change the past."""
import numpy as np
import pandas as pd

from fbt.backtest import run_backtest
from fbt.signals import ewmac_forecast, zscore_reversion_forecast


def _scramble_future(cont: pd.DataFrame, cut: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = cont.copy()
    noise = np.exp(rng.normal(0, 0.05, len(out) - cut))
    for col in ["open", "high", "low", "close"]:
        out.iloc[cut:, out.columns.get_loc(col)] *= noise
    return out


def test_signals_are_causal(cont):
    cut = len(cont) - 200
    alt = _scramble_future(cont, cut)
    for fn in (lambda s: ewmac_forecast(s, 16, 64), lambda s: zscore_reversion_forecast(s, 20)):
        a, b = fn(cont["close"]), fn(alt["close"])
        pd.testing.assert_series_equal(a.iloc[:cut], b.iloc[:cut])


def test_backtest_is_causal(cont, spec):
    """P&L up to day cut-1 is unchanged when prices from day cut onward change."""
    cut = len(cont) - 200
    alt = _scramble_future(cont, cut)
    a = run_backtest(cont, ewmac_forecast(cont["close"], 16, 64), spec).daily
    b = run_backtest(alt, ewmac_forecast(alt["close"], 16, 64), spec).daily
    pd.testing.assert_series_equal(a["pnl"].iloc[:cut], b["pnl"].iloc[:cut])
    # the position traded at the open of day `cut` was decided at close cut-1
    assert a["position"].iloc[cut] == b["position"].iloc[cut]


def test_leaky_backtest_looks_better(cont, spec):
    """Using tomorrow's signal today should flatter results - and our honest
    version must not behave like the leaky one."""
    fc = ewmac_forecast(cont["close"], 4, 8)
    honest = run_backtest(cont, fc, spec).returns
    leaky = run_backtest(cont, fc.shift(-1), spec).returns
    assert leaky.mean() > honest.mean()
