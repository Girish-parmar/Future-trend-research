# Futures Trend Research

A research-grade backtest of a trend-following strategy on **Micro E-mini S&P 500 (MES)** and **Micro Gold (MGC)** futures, built to answer one question honestly: *is the edge real, or did the backtest invent it?*

It covers the full research loop: contract-level data → roll handling → signal → position sizing → realistic execution and costs → walk-forward optimisation → overfitting and robustness checks → report. An optional C++ version of the core execution loop reproduces the Python results to within $1e-13.

> **Data note.** The results below were produced on **synthetic** contract-level data (see [Why synthetic data first](#why-synthetic-data-first)). Run `scripts/download_data.py` and `scripts/run_research.py --source continuous` on your own machine to regenerate every table and chart on real market data.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                      # 18 tests (+1 C++ test if built)

# validation runs on synthetic markets
python scripts/run_research.py --source synthetic --trend-strength 0   --label synthetic_null
python scripts/run_research.py --source synthetic --trend-strength 1.5 --label synthetic_trend

# real data (Yahoo Finance, run on your own PC)
python scripts/download_data.py
python scripts/run_research.py --source continuous --data-dir data/real --label real
```

Each run writes `results/<label>/`: `results.md` (all tables), `metrics.json` and the charts.

## Project layout

```
src/fbt/
  contracts.py    contract specs (multiplier, tick size, fees) for MES and MGC
  data.py         loading, cleaning, roll schedule, back-adjustment, synthetic generator
  signals.py      EWMA crossover trend signal, z-score mean reversion (all causal)
  backtest.py     next-open execution, vol-targeted sizing, fees, slippage, roll costs
  metrics.py      Sharpe, Sortino, drawdown, Calmar, VaR / CVaR, skew, kurtosis
  walkforward.py  parameter grid and rolling walk-forward optimisation
  robustness.py   parameter plateau, Monte Carlo drawdown, White's Reality Check, Deflated Sharpe
  plots.py        charts
scripts/          run_research.py, download_data.py, compare_cpp.py
cpp/              optional C++17 execution loop + CMake
tests/            roll P&L, look-ahead, costs, metrics, robustness, C++ parity
docs/             job_mapping.md, interview_notes.md
```

## Method

**1. Data and contract rolls.** The engine takes contract-level daily bars (`date, contract, expiry, open, high, low, close, volume`), the format Databento or Interactive Brokers export. It holds the front contract until 5 trading days before expiry, rolls at the open, and builds an additively back-adjusted ("Panama") continuous series. The gap is measured between the two contracts' opens on the roll day, so a point move in the continuous series is exactly the P&L of a trader who rolls at the open. `tests/test_roll.py` proves this by rebuilding the P&L contract by contract.

**2. Signal.** Exponentially weighted moving-average crossover, `(EWMA_fast − EWMA_slow) / price volatility`, scaled to an average absolute value of 10 and capped at ±20. The scaling uses an expanding window, so nothing is learned from the future. The headline run uses **16/64 days, fixed before seeing any result**.

**3. Sizing.** Volatility targeting: 10% annual risk for the portfolio, split equally between the two markets, using a 36-day EWMA of price changes. Positions are whole contracts, with a no-trade buffer to avoid churning on small forecast changes. Capital is fixed at $250,000 (no compounding), so risk is constant through time.

**4. Execution and costs.** The forecast is known at the close of day *t*; the trade happens at the **open of day t+1**. Each contract traded costs $0.85 per side in fees (an all-in assumption) plus **1 tick of slippage** per side. On roll days both legs are paid for (sell the old contract, buy the new one).

**5. Walk-forward optimisation.** Grid of 15 parameter sets (fast span 4 to 64, slow = 2x, 4x or 8x fast). For each year, the best set is chosen on the previous 4 years only and traded on the next, unseen year. The out-of-sample years are stitched together and backtested once, so the cost of switching parameters is included.

**6. Robustness and overfitting checks.**
- *Parameter stability:* Sharpe heatmap over the grid plus a "plateau" score (average of each cell and its neighbours). A good result surrounded by bad ones is likely noise.
- *Monte Carlo drawdown:* 2,000 stationary block bootstraps of the out-of-sample returns give a distribution of max drawdown and Sharpe, not just the one path history happened to take.
- *White's Reality Check:* is the best of the 15 tested sets better than zero after accounting for having searched over all 15?
- *Deflated Sharpe Ratio* (Bailey and López de Prado): probability the true Sharpe is above zero after correcting for the number of trials, fat tails and sample length.
- *Look-ahead checks:* tests that scrambling future prices leaves every past signal and P&L unchanged, and a deliberately leaky run (trading on tomorrow's signal) to show how much look-ahead would flatter results.
- *Cost sensitivity:* Sharpe at 0, 1, 2 and 3 ticks of slippage.

## Results

### Why synthetic data first

A backtest pipeline should be validated on markets where the right answer is known before it is trusted on real ones. Two synthetic markets were generated (GARCH volatility clustering, fat-tailed shocks, quarterly contracts with carry, 2010 to 2025):

- **Null market** (`trend_strength = 0`): a driftless random walk. No strategy has an edge, so the pipeline should *not* find one.
- **Trend market** (`trend_strength = 1.5`): persistent up/flat/down regimes. A trend edge exists, so the pipeline *should* find it.

| | Null market | Trend market |
|---|---|---|
| Fixed 16/64, net Sharpe (gross) | 0.14 (0.19) | **0.93** (0.99) |
| In-sample best of 15 sets, Sharpe | 0.21 | 1.02 |
| Walk-forward out-of-sample Sharpe, 2016-2025 | **−0.14** | **1.11** |
| Walk-forward max drawdown | −39.2% | −10.3% |
| White's Reality Check p-value | 0.54 (not significant) | **0.003** |
| Deflated Sharpe probability | 0.28 | **0.97** |
| Monte Carlo: chance OOS Sharpe < 0 | 67% | 0.1% |
| Monte Carlo: 5% worst max drawdown | −67.0% | −25.9% |

**Reading it.** On the null market the in-sample best looks mildly positive (0.21), but it collapses out of sample (−0.14), and every overfitting check correctly says "no evidence of an edge". On the trend market the edge survives walk-forward, the Reality Check and the Deflated Sharpe. That is the behaviour a research pipeline needs before its output on real data means anything. (The OOS Sharpe being higher than the full-period figure in the trend market reflects the different period, 2016-2025, not skill.)

**Trend market, portfolio detail (fixed 16/64):** annual return 7.8%, volatility 8.4%, max drawdown −17.0%, 1-day VaR 95% 0.76% of capital (CVaR 1.16%), cost drag 0.52% a year. MES and MGC returns are uncorrelated (−0.01), which is why the portfolio Sharpe beats either market alone (0.41 and 0.90).

**Look-ahead demonstration (trend market):** trading on tomorrow's signal lifts Sharpe from 0.41 to 0.73 on MES and from 0.90 to 1.16 on MGC. A one-day timing bug is enough to fake a large part of an edge.

**Cost sensitivity (trend market):** MES Sharpe falls from 0.45 to 0.33 between 0 and 3 ticks of slippage; MGC from 0.91 to 0.87. The faster-trading market is the more cost-sensitive one.

![Equity curve](results/synthetic_trend/portfolio_equity.png)

| Parameter stability, null market (MES) | Walk-forward, trend market (MGC) |
|---|---|
| ![heatmap](results/synthetic_null/MES_param_heatmap.png) | ![wfo](results/synthetic_trend/MGC_walk_forward.png) |

![Monte Carlo drawdown](results/synthetic_trend/monte_carlo_drawdown.png)

Full tables, including every walk-forward fold: [`results/synthetic_trend/results.md`](results/synthetic_trend/results.md) and [`results/synthetic_null/results.md`](results/synthetic_null/results.md).

## Running on real data

- **Quick look (free):** `scripts/download_data.py` pulls Yahoo Finance `ES=F` and `GC=F` (same prices as MES and MGC). These are front-month continuous series *without* contract detail, so roll gaps stay in the data and roll costs are not charged. Use it as a first look.
- **Proper run:** export contract-level daily bars (for example from Databento or Interactive Brokers) to `data/real/MES_contracts.csv` and `data/real/MGC_contracts.csv` in the format above, then run with `--source contracts`. Rolls and back-adjustment are then handled exactly as tested.

## Optional C++ core

`cpp/backtest_core.cpp` is the daily execution loop (positions, buffer, fills, roll legs, costs) in C++17. `scripts/compare_cpp.py` feeds it the same inputs as the Python engine and checks the results match (max P&L difference about $6e-14 over 3,387 days).

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build
python scripts/compare_cpp.py
```

## Assumptions and limitations

- **Synthetic results are a validation, not evidence of a real edge.** They show the pipeline finds an edge only when one exists. Real-market conclusions need real data.
- **Costs are assumptions:** $0.85 per contract per side all-in and 1 tick of slippage. Real fees depend on the broker; slippage grows with size and in fast markets. Micro contracts at this size are small relative to market depth, so market impact is ignored.
- **Daily bars only:** fills at the open price plus slippage. No intraday path, no limit orders, no partial fills.
- **Roll rule is calendar-based** (5 days before expiry). Real liquidity can move earlier, especially in gold.
- **Fixed capital, no compounding,** no margin or interest on cash modelled.
- **Small search space:** 15 parameter sets, one signal family, two markets. Deflated Sharpe and the Reality Check are only as good as the honest count of everything tried.
- **Yahoo continuous data** keeps roll jumps and has no contract detail (see above).

## Next steps

- Run on contract-level data for ES, NQ, GC, CL and ZN; add more markets to the portfolio.
- Add a second signal family (carry, or the mean-reversion signal already in `signals.py`) and combine forecasts.
- Store bars in SQL (SQLite or Postgres) and add a live data feed through a broker API for paper trading.
- Port the full engine (not just the loop) to C++ or Rust.

## How this maps to the role

See [`docs/job_mapping.md`](docs/job_mapping.md). Plain-language notes on every concept used here: [`docs/interview_notes.md`](docs/interview_notes.md).

---
Author: Gireesh Parmar · MIT License
