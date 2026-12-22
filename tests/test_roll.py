"""Roll handling: the back-adjusted series must reproduce real per-contract P&L."""
import numpy as np


def test_rolls_happen_before_expiry(raw, cont, spec):
    expiry = raw.drop_duplicates("contract").set_index("contract")["expiry"]
    for d, c in cont["contract"].items():
        assert d < expiry[c], "we must never hold a contract on/after its expiry"
    assert cont["roll"].sum() >= 18  # ~4 rolls a year for 5 years


def test_one_contract_pnl_matches_contract_level_data(raw, cont):
    """Holding +1 contract: continuous close-to-close == actual contract P&L."""
    px = raw.set_index(["date", "contract"])
    cont_pnl = cont["close"].diff().iloc[1:]
    real = []
    dates, contracts = cont.index, cont["contract"].to_numpy()
    for k in range(1, len(cont)):
        d, prev_d = dates[k], dates[k - 1]
        new_c, old_c = contracts[k], contracts[k - 1]
        if new_c == old_c:
            real.append(px.loc[(d, new_c), "close"] - px.loc[(prev_d, old_c), "close"])
        else:  # overnight in the old contract, then intraday in the new one
            real.append(px.loc[(d, old_c), "open"] - px.loc[(prev_d, old_c), "close"]
                        + px.loc[(d, new_c), "close"] - px.loc[(d, new_c), "open"])
    np.testing.assert_allclose(cont_pnl.to_numpy(), np.array(real), atol=1e-6)


def test_latest_prices_are_unadjusted(raw, cont):
    last = cont.index[-1]
    c = cont["contract"].iloc[-1]
    raw_close = raw[(raw.date == last) & (raw.contract == c)]["close"].iloc[0]
    assert cont["close"].iloc[-1] == raw_close
