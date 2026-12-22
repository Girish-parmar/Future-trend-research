import numpy as np
import pandas as pd
import pytest

from fbt import metrics


def test_sharpe_known_value():
    r = pd.Series([0.01, -0.005] * 126)
    expected = np.sqrt(252) * r.mean() / r.std()
    assert metrics.sharpe(r) == pytest.approx(expected)


def test_max_drawdown_known_path():
    r = pd.Series([0.10, -0.05, -0.10, 0.02, 0.20])
    # cumulative: 0.10, 0.05, -0.05, -0.03, 0.17 -> peak 0.10 to trough -0.05
    assert metrics.max_drawdown(r) == pytest.approx(-0.15)


def test_var_is_positive_loss_and_cvar_is_worse():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 5000))
    var, cvar = metrics.var_historical(r), metrics.cvar_historical(r)
    assert 0.014 < var < 0.019     # about 1.645 standard deviations
    assert cvar > var
    assert metrics.var_parametric(r) == pytest.approx(0.01645, abs=0.001)
