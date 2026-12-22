# Results: synthetic_trend

Source: `synthetic`, trend_strength=1.5
Capital $250,000, vol target 10% split equally, slippage 1.0 tick/side.

## Performance

| run | ann_return_pct | ann_vol_pct | sharpe | gross_sharpe | max_drawdown_pct | var95_hist_pct | cvar95_hist_pct | cost_drag_pct_per_year |
|---|---|---|---|---|---|---|---|---|
| Portfolio, fixed 16/64 | 7.795 | 8.366 | 0.932 | 0.994 | -16.956 | 0.756 | 1.158 | 0.522 |
| Portfolio, walk-forward OOS | 10.448 | 9.459 | 1.105 | 1.161 | -10.262 | 0.841 | 1.279 | 0.534 |
| MES, fixed 16/64 | 2.399 | 5.87 | 0.409 | 0.474 | -13.528 | 0.498 | 0.895 | 0.382 |
| MGC, fixed 16/64 | 5.395 | 6.027 | 0.895 | 0.919 | -12.929 | 0.51 | 0.85 | 0.14 |
| MES, walk-forward OOS | 3.282 | 6.65 | 0.494 | 0.552 | -10.876 | 0.578 | 0.964 | 0.387 |
| MGC, walk-forward OOS | 7.166 | 6.601 | 1.086 | 1.108 | -9.794 | 0.571 | 0.927 | 0.148 |

## Overfitting checks

- In-sample best of 15 parameter sets: fast/slow 16/64 with Sharpe 1.02.
- White's Reality Check p-value (is the best one just luck of the search?): 0.003
- Deflated Sharpe probability (true Sharpe > 0 after 15 trials): 0.967
- Monte Carlo (OOS): actual max DD -10.26%, median -15.47%, 5% worst -25.91%, chance Sharpe < 0: 0.001

- MES: look-ahead demo (trading on tomorrow's signal) Sharpe 0.73 vs honest 0.41
- MGC: look-ahead demo (trading on tomorrow's signal) Sharpe 1.16 vs honest 0.90

## Walk-forward folds

### MES

| test_year | train | chosen_fast_slow | train_sharpe | test_sharpe |
|---|---|---|---|---|
| 2016 | 2012-11-30 to 2015-12-31 | 64/256 | 0.29 | 1.51 |
| 2017 | 2013-01-01 to 2016-12-30 | 64/256 | 0.5 | -0.19 |
| 2018 | 2014-01-01 to 2017-12-29 | 32/128 | 0.68 | 1.82 |
| 2019 | 2015-01-01 to 2018-12-31 | 64/128 | 1.03 | 0.3 |
| 2020 | 2016-01-01 to 2019-12-31 | 64/128 | 1.06 | 0.84 |
| 2021 | 2017-01-02 to 2020-12-31 | 32/128 | 0.94 | 0.02 |
| 2022 | 2018-01-01 to 2021-12-31 | 64/128 | 0.88 | -0.15 |
| 2023 | 2019-01-01 to 2022-12-30 | 64/128 | 0.24 | -0.01 |
| 2024 | 2020-01-01 to 2023-12-29 | 64/512 | 0.21 | -0.14 |
| 2025 | 2021-01-01 to 2024-12-31 | 32/64 | 0.35 | 0.15 |

### MGC

| test_year | train | chosen_fast_slow | train_sharpe | test_sharpe |
|---|---|---|---|---|
| 2016 | 2012-11-30 to 2015-12-31 | 32/64 | -0.0 | 1.45 |
| 2017 | 2013-01-01 to 2016-12-30 | 16/32 | 0.77 | 1.4 |
| 2018 | 2014-01-01 to 2017-12-29 | 8/64 | 0.81 | 0.38 |
| 2019 | 2015-01-01 to 2018-12-31 | 8/64 | 1.21 | 0.0 |
| 2020 | 2016-01-01 to 2019-12-31 | 8/64 | 1.23 | 1.89 |
| 2021 | 2017-01-02 to 2020-12-31 | 16/64 | 1.14 | 0.63 |
| 2022 | 2018-01-01 to 2021-12-31 | 16/64 | 0.87 | 1.85 |
| 2023 | 2019-01-01 to 2022-12-30 | 16/32 | 1.21 | 0.03 |
| 2024 | 2020-01-01 to 2023-12-29 | 16/64 | 1.21 | 2.64 |
| 2025 | 2021-01-01 to 2024-12-31 | 16/32 | 1.44 | -1.14 |

## Cost sensitivity (net Sharpe)

| slippage_ticks | MES | MGC |
|---|---|---|
| 0.0 | 0.448 | 0.908 |
| 1.0 | 0.409 | 0.895 |
| 2.0 | 0.37 | 0.883 |
| 3.0 | 0.331 | 0.87 |
