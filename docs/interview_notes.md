# Interview notes: the ideas behind this project, in plain words

## The strategy
- **Trend following (time-series momentum):** buy what has been rising, sell what has been falling, in each market on its own. Measured here by a fast moving average minus a slow one, divided by volatility so the signal means the same thing in calm and wild markets.
- **Why 16/64:** a standard medium-term setting picked *before* testing, so the headline result is not the product of a search.
- **Volatility targeting:** hold fewer contracts when a market is volatile, more when it is calm, so each market contributes a steady amount of risk.

## Futures mechanics
- **Contract specs:** MES = $5 x S&P 500 index, tick 0.25 = $1.25. MGC = 10 oz gold, tick $0.10 = $1.00.
- **Rolls:** futures expire, so a position must be moved to the next contract. The price gap between contracts is not profit or loss.
- **Back-adjustment:** shift past prices by the roll gaps so the series is smooth and point moves equal real P&L. Additive adjustment keeps P&L in dollars correct; the cost is that very old prices can look odd (even negative over long histories).
- **US trading hours:** CME equity index and metals futures trade nearly 24 hours, Sunday to Friday, with a one-hour daily break (4 to 5 pm US Central time). The cash equity session is 9:30 am to 4 pm New York time, which is 8 pm to 2:30 am IST in winter.

## How a backtest can mislead (and what this repo does)
| Trap | What it is | What this repo does |
|---|---|---|
| Look-ahead bias | Using information you would not have had at the time | Signals use data up to today's close; trades happen at tomorrow's open; tests scramble future prices and check the past is unchanged |
| Overfitting | Tuning parameters until they fit past noise | Fixed headline params, walk-forward, parameter plateau view |
| Data-mining bias | Trying many ideas and reporting the best one | White's Reality Check and Deflated Sharpe count all 15 trials |
| Ignoring costs | Fees and slippage can erase small edges | Fees + slippage on every trade and on both roll legs; sensitivity table |
| Roll errors | Treating roll gaps as P&L | Back-adjusted series, verified contract by contract in tests |
| Survivorship / data errors | Bad ticks, missing days | Cleaning step; note that real-data checks are still needed |
| One lucky path | History is one sample | Monte Carlo bootstrap of drawdown and Sharpe |

## Metrics
- **Sharpe ratio:** average daily return / standard deviation of daily returns, x sqrt(252). Return per unit of risk.
- **Sortino:** like Sharpe, but only counts downside volatility.
- **Max drawdown:** the largest fall from a peak in cumulative P&L.
- **VaR 95% (1-day):** a loss you expect to exceed on only 5% of days. Historical = from actual returns; parametric = assuming a normal distribution.
- **CVaR (expected shortfall):** the average loss on those worst 5% of days. Always worse than VaR.
- **Deflated Sharpe probability:** chance the true Sharpe is above zero after allowing for how many things were tried.
- **Reality Check p-value:** chance of seeing a "best" result this good if no strategy had any edge.

## Likely questions about this project
- *Why synthetic data?* To check the pipeline gets the right answer when the answer is known: no edge in a random walk, a real edge in a trending market. Then run on real data.
- *Why did walk-forward pick different parameters each year?* Neighbouring settings have similar Sharpe, so small changes in the data flip the choice. That is a sign the exact parameter does not matter much, which is good.
- *What would you add next?* Contract-level real data, more markets, a carry signal, SQL storage, a broker API for paper trading, a full C++ or Rust engine.
