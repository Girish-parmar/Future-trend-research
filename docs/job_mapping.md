# How this project maps to the Quant Developer Intern requirements

| Requirement in the job post | Where it is in this repo | Honest status |
|---|---|---|
| Take ideas from hypothesis to backtest | `scripts/run_research.py`, README "Method" | Done for one signal family |
| Strong Python (pandas, NumPy, SciPy) | whole `src/fbt` package | Done |
| C++ or Rust | `cpp/backtest_core.cpp`, parity check in `scripts/compare_cpp.py` | Core loop only (optional part) |
| Realistic costs and slippage | `backtest.py` (`CostModel`), cost-sensitivity table | Done (assumed fees) |
| Contract specs, contract-roll handling | `contracts.py`, `data.py`, `tests/test_roll.py` | Done, calendar roll |
| Walk-forward testing and optimisation | `walkforward.py` | Done, rolling 4y train / 1y test |
| Checks for look-ahead bias | `tests/test_lookahead.py`, leaky-run demo | Done |
| Overfitting, robustness, data-mining bias | `robustness.py`: plateau, Monte Carlo drawdown, White's Reality Check, Deflated Sharpe | Done |
| Combining survivors into a portfolio | `backtest.combine`, equal-risk MES + MGC | Basic (equal risk) |
| Risk metrics: Sharpe, drawdown, VaR | `metrics.py` | Done |
| Data cleaning and pipelines | `data.clean_contracts`, loaders | Batch only; no real-time feed |
| Clean, tested, version-controlled code | 19 pytest tests, Git repo | Done |
| Document assumptions and results | README, `results/*/results.md` | Done |
| SQL, broker / market-data APIs | not covered | Next step (see README) |
| US exchange structure, futures basics | contract specs, rolls, sessions in notes | Partly, in `docs/interview_notes.md` |
