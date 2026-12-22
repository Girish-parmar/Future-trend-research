# Results: synthetic_null

Source: `synthetic`, trend_strength=0.0
Capital $250,000, vol target 10% split equally, slippage 1.0 tick/side.

## Performance

| run | ann_return_pct | ann_vol_pct | sharpe | gross_sharpe | max_drawdown_pct | var95_hist_pct | cvar95_hist_pct | cost_drag_pct_per_year |
|---|---|---|---|---|---|---|---|---|
| Portfolio, fixed 16/64 | 1.085 | 7.579 | 0.143 | 0.185 | -21.886 | 0.719 | 1.082 | 0.32 |
| Portfolio, walk-forward OOS | -1.104 | 8.177 | -0.135 | -0.085 | -39.193 | 0.818 | 1.212 | 0.411 |
| MES, fixed 16/64 | -0.965 | 5.102 | -0.189 | -0.146 | -33.291 | 0.456 | 0.79 | 0.222 |
| MGC, fixed 16/64 | 2.05 | 5.605 | 0.366 | 0.383 | -13.079 | 0.496 | 0.811 | 0.099 |
| MES, walk-forward OOS | -4.332 | 5.243 | -0.826 | -0.76 | -52.988 | 0.497 | 0.857 | 0.347 |
| MGC, walk-forward OOS | 3.229 | 6.17 | 0.523 | 0.534 | -14.609 | 0.576 | 0.894 | 0.064 |

## Overfitting checks

- In-sample best of 15 parameter sets: fast/slow 16/64 with Sharpe 0.21.
- White's Reality Check p-value (is the best one just luck of the search?): 0.543
- Deflated Sharpe probability (true Sharpe > 0 after 15 trials): 0.279
- Monte Carlo (OOS): actual max DD -39.19%, median -34.53%, 5% worst -66.96%, chance Sharpe < 0: 0.669

- MES: look-ahead demo (trading on tomorrow's signal) Sharpe 0.17 vs honest -0.19
- MGC: look-ahead demo (trading on tomorrow's signal) Sharpe 0.66 vs honest 0.37

## Walk-forward folds

### MES

| test_year | train | chosen_fast_slow | train_sharpe | test_sharpe |
|---|---|---|---|---|
| 2016 | 2012-11-30 to 2015-12-31 | 16/32 | 0.29 | 0.37 |
| 2017 | 2013-01-01 to 2016-12-30 | 16/32 | 0.22 | -1.14 |
| 2018 | 2014-01-01 to 2017-12-29 | 32/64 | -0.25 | -0.94 |
| 2019 | 2015-01-01 to 2018-12-31 | 4/8 | -0.05 | -2.54 |
| 2020 | 2016-01-01 to 2019-12-31 | 64/256 | -0.1 | -1.36 |
| 2021 | 2017-01-02 to 2020-12-31 | 64/256 | -0.38 | -0.04 |
| 2022 | 2018-01-01 to 2021-12-31 | 8/16 | -0.05 | -1.32 |
| 2023 | 2019-01-01 to 2022-12-30 | 16/64 | -0.31 | -0.63 |
| 2024 | 2020-01-01 to 2023-12-29 | 16/64 | -0.4 | -0.08 |
| 2025 | 2021-01-01 to 2024-12-31 | 16/64 | -0.25 | -0.7 |

### MGC

| test_year | train | chosen_fast_slow | train_sharpe | test_sharpe |
|---|---|---|---|---|
| 2016 | 2012-11-30 to 2015-12-31 | 64/128 | 0.38 | 1.22 |
| 2017 | 2013-01-01 to 2016-12-30 | 64/512 | 0.73 | 0.87 |
| 2018 | 2014-01-01 to 2017-12-29 | 64/512 | 1.01 | -0.09 |
| 2019 | 2015-01-01 to 2018-12-31 | 64/512 | 0.89 | 1.99 |
| 2020 | 2016-01-01 to 2019-12-31 | 64/512 | 1.1 | 1.2 |
| 2021 | 2017-01-02 to 2020-12-31 | 64/512 | 0.95 | -0.01 |
| 2022 | 2018-01-01 to 2021-12-31 | 64/512 | 0.8 | 0.45 |
| 2023 | 2019-01-01 to 2022-12-30 | 64/512 | 0.89 | -0.23 |
| 2024 | 2020-01-01 to 2023-12-29 | 64/512 | 0.42 | 0.59 |
| 2025 | 2021-01-01 to 2024-12-31 | 16/32 | 0.2 | -1.13 |

## Cost sensitivity (net Sharpe)

| slippage_ticks | MES | MGC |
|---|---|---|
| 0.0 | -0.163 | 0.375 |
| 1.0 | -0.189 | 0.366 |
| 2.0 | -0.215 | 0.356 |
| 3.0 | -0.241 | 0.347 |
