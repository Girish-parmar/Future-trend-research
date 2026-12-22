import numpy as np
import pandas as pd

from fbt.robustness import (deflated_sharpe, monte_carlo_drawdowns, plateau_scores,
                            whites_reality_check)


def test_reality_check_on_noise_is_not_significant():
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 0.01, (2000, 20)))
    assert whites_reality_check(noise, n_boot=300)["p_value"] > 0.05


def test_reality_check_finds_real_edge():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (2000, 10))
    x[:, 3] += 0.001          # Sharpe ~1.6
    assert whites_reality_check(pd.DataFrame(x), n_boot=300)["p_value"] < 0.05


def test_deflated_sharpe_penalises_many_trials():
    r = pd.Series(np.random.default_rng(3).normal(0.0004, 0.01, 2500))
    few = deflated_sharpe(r, n_trials=2)["deflated_sharpe_prob"]
    many = deflated_sharpe(r, n_trials=500)["deflated_sharpe_prob"]
    assert many < few


def test_monte_carlo_shapes():
    r = pd.Series(np.random.default_rng(4).normal(0.0003, 0.01, 1000))
    mc = monte_carlo_drawdowns(r, n_sims=200)
    assert mc.shape == (200, 3)
    assert (mc["max_drawdown"] <= 0).all()


def test_plateau_smooths_spike():
    g = pd.DataFrame(np.zeros((3, 3)))
    g.iloc[1, 1] = 3.0
    p = plateau_scores(g)
    assert p.iloc[1, 1] < 3.0
