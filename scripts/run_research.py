"""Run the full research pipeline and write results/<label>/.

Examples
--------
Synthetic "null" market (no edge exists - checks we don't invent one):
    python scripts/run_research.py --source synthetic --trend-strength 0 --label synthetic_null

Synthetic market with a known trend edge (checks we can find a real one):
    python scripts/run_research.py --source synthetic --trend-strength 1.5 --label synthetic_trend

Real data (after scripts/download_data.py):
    python scripts/run_research.py --source continuous --data-dir data/real --label real
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fbt import plots  # noqa: E402
from fbt.backtest import BacktestConfig, CostModel, combine, run_backtest  # noqa: E402
from fbt.contracts import get_spec  # noqa: E402
from fbt.data import (build_continuous, load_contracts_csv, load_continuous_csv,  # noqa: E402
                      make_synthetic_contracts)
from fbt.metrics import max_drawdown, summary  # noqa: E402
from fbt.robustness import (deflated_sharpe, monte_carlo_drawdowns, plateau_scores,  # noqa: E402
                            sharpe_grid, whites_reality_check)
from fbt.signals import ewmac_forecast  # noqa: E402
from fbt.walkforward import folds_table, param_grid, walk_forward  # noqa: E402

FIXED_PARAMS = (16, 64)   # chosen BEFORE looking at results: a standard medium-term trend
SYNTH = {  # start price, annual vol, annual carry, seed
    "MES": (1100.0, 0.18, 0.01, 1),
    "MGC": (1100.0, 0.16, 0.03, 2),
}


def load_market(sym: str, args) -> pd.DataFrame:
    spec = get_spec(sym)
    if args.source == "synthetic":
        px, vol, carry, seed = SYNTH[sym]
        raw = make_synthetic_contracts(spec, start_price=px, annual_vol=vol, carry_annual=carry,
                                       trend_strength=args.trend_strength, seed=seed + args.seed)
        out = ROOT / "data" / args.label
        out.mkdir(parents=True, exist_ok=True)
        raw.to_csv(out / f"{sym}_contracts.csv", index=False)
        return build_continuous(raw, spec)
    if args.source == "contracts":
        return build_continuous(load_contracts_csv(Path(args.data_dir) / f"{sym}_contracts.csv"), spec)
    return load_continuous_csv(Path(args.data_dir) / f"{sym}_continuous.csv")


def fmt_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "contracts", "continuous"], default="synthetic")
    ap.add_argument("--data-dir", default="data/real")
    ap.add_argument("--markets", default="MES,MGC")
    ap.add_argument("--trend-strength", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="synthetic_null")
    ap.add_argument("--capital", type=float, default=250_000)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--mc-sims", type=int, default=2000)
    args = ap.parse_args()

    out = ROOT / "results" / args.label
    out.mkdir(parents=True, exist_ok=True)
    markets = [m.strip().upper() for m in args.markets.split(",")]
    weight = 1.0 / len(markets)
    grid = param_grid()

    fixed, oos, grids, per_market, folds_all, cost_rows = {}, {}, {}, {}, {}, []
    for sym in markets:
        spec = get_spec(sym)
        cont = load_market(sym, args)
        cfg = BacktestConfig(capital=args.capital, risk_weight=weight,
                             costs=CostModel(slippage_ticks=args.slippage_ticks))
        fc = ewmac_forecast(cont["close"], *FIXED_PARAMS)
        res = run_backtest(cont, fc, spec, cfg)
        fixed[sym] = res

        folds, oos_res, rets = walk_forward(cont, spec, cfg, grid)
        oos[sym], grids[sym], folds_all[sym] = oos_res, rets, folds_table(folds)

        # look-ahead demonstration: trade on tomorrow's forecast (deliberately wrong)
        leaky = run_backtest(cont, fc.shift(-1), spec, cfg)
        # cost sensitivity
        for ticks in (0, 1, 2, 3):
            c2 = BacktestConfig(capital=args.capital, risk_weight=weight,
                                costs=CostModel(slippage_ticks=ticks))
            cost_rows.append({"market": sym, "slippage_ticks": ticks,
                              "sharpe": round(summary(run_backtest(cont, fc, spec, c2).returns)["sharpe"], 3)})

        per_market[sym] = {
            "rows": len(cont), "start": str(cont.index[0].date()), "end": str(cont.index[-1].date()),
            "rolls": int(cont["roll"].sum()),
            "fixed_params": summary(res.returns, res.gross_returns, res.daily["traded"]),
            "walk_forward_oos": summary(oos_res.returns, oos_res.gross_returns, oos_res.daily["traded"]),
            "leaky_lookahead_sharpe": summary(leaky.returns)["sharpe"],
        }
        g = sharpe_grid(rets)
        plots.sharpe_heatmap(g, out / f"{sym}_param_heatmap.png", f"{sym}: Sharpe across EWMA settings")
        plots.walk_forward_bars(folds_all[sym], out / f"{sym}_walk_forward.png",
                                f"{sym}: walk-forward, train (4y) vs test (1y)")
        pb = plateau_scores(g).stack().idxmax()
        per_market[sym]["plateau_best"] = f"fast {int(pb[0])}, slow x{int(pb[1])}"
        gb = g.stack().idxmax()
        per_market[sym]["grid_best"] = f"fast {int(gb[0])}, slow x{int(gb[1])}"

    # ---- portfolio --------------------------------------------------------
    port = combine(fixed)
    port_oos = combine(oos)
    port_oos = port_oos[port_oos.index >= max(r.daily.index[0] for r in oos.values())]
    port_grid = sum(grids.values()).dropna()
    port_grid = port_grid[port_grid.index >= port_oos.index[0] - pd.DateOffset(years=4)]
    trial_sharpes = port_grid.apply(lambda s: summary(s)["sharpe"])
    best_col = trial_sharpes.idxmax()

    mc = monte_carlo_drawdowns(port_oos["ret"], n_sims=args.mc_sims)
    wrc = whites_reality_check(port_grid)
    wrc["best"] = f"{int(best_col[0])}/{int(best_col[1])}"
    dsr = deflated_sharpe(port_grid[best_col], n_trials=len(grid), trial_sharpes=trial_sharpes)
    corr = pd.concat({k: v.returns for k, v in fixed.items()}, axis=1).corr().iloc[0, 1] \
        if len(markets) == 2 else None

    results = {
        "label": args.label, "source": args.source, "trend_strength": args.trend_strength,
        "markets": markets, "fixed_params": FIXED_PARAMS, "capital": args.capital,
        "slippage_ticks": args.slippage_ticks, "per_market": per_market,
        "portfolio_fixed": summary(port["ret"], port["gross_ret"]),
        "portfolio_walk_forward_oos": summary(port_oos["ret"], port_oos["gross_ret"]),
        "portfolio_in_sample_best": {"params": f"{int(best_col[0])}/{int(best_col[1])}", "sharpe": round(float(trial_sharpes.max()), 3)},
        "market_correlation": None if corr is None else round(float(corr), 3),
        "monte_carlo_oos": {
            "sims": args.mc_sims,
            "actual_max_dd_pct": round(100 * max_drawdown(port_oos["ret"]), 2),
            "median_max_dd_pct": round(100 * mc["max_drawdown"].median(), 2),
            "p5_worst_max_dd_pct": round(100 * mc["max_drawdown"].quantile(0.05), 2),
            "p_sharpe_below_0": round(float((mc["sharpe"] < 0).mean()), 3),
            "sharpe_5_95": [round(float(mc["sharpe"].quantile(q)), 2) for q in (0.05, 0.95)],
        },
        "whites_reality_check": wrc,
        "deflated_sharpe": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dsr.items()},
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str))

    plots.equity_and_drawdown(port["ret"], port["gross_ret"], port_oos["ret"],
                              out / "portfolio_equity.png", f"Portfolio ({' + '.join(markets)}) - {args.label}")
    plots.mc_drawdown_hist(mc, max_drawdown(port_oos["ret"]), out / "monte_carlo_drawdown.png",
                           "Monte Carlo max drawdown (walk-forward OOS returns)")
    cost_df = pd.DataFrame(cost_rows)
    plots.cost_sensitivity(cost_df.groupby("slippage_ticks", as_index=False)["sharpe"].mean(),
                           out / "cost_sensitivity.png", "Average market Sharpe vs slippage")

    # ---- markdown report --------------------------------------------------
    keys = ["ann_return_pct", "ann_vol_pct", "sharpe", "gross_sharpe", "max_drawdown_pct",
            "var95_hist_pct", "cvar95_hist_pct", "cost_drag_pct_per_year"]
    rows = []
    for name, d in [("Portfolio, fixed 16/64", results["portfolio_fixed"]),
                    ("Portfolio, walk-forward OOS", results["portfolio_walk_forward_oos"])] + \
                   [(f"{s}, fixed 16/64", per_market[s]["fixed_params"]) for s in markets] + \
                   [(f"{s}, walk-forward OOS", per_market[s]["walk_forward_oos"]) for s in markets]:
        rows.append({"run": name, **{k: d.get(k, "") for k in keys}})
    md = [f"# Results: {args.label}", "",
          f"Source: `{args.source}`" + (f", trend_strength={args.trend_strength}" if args.source == "synthetic" else ""),
          f"Capital ${args.capital:,.0f}, vol target 10% split equally, slippage {args.slippage_ticks} tick/side.", "",
          "## Performance", "", fmt_table(pd.DataFrame(rows)), "",
          "## Overfitting checks", "",
          f"- In-sample best of {len(grid)} parameter sets: fast/slow {int(best_col[0])}/{int(best_col[1])} with Sharpe {trial_sharpes.max():.2f}.",
          f"- White's Reality Check p-value (is the best one just luck of the search?): {wrc['p_value']:.3f}",
          f"- Deflated Sharpe probability (true Sharpe > 0 after {len(grid)} trials): {dsr['deflated_sharpe_prob']:.3f}",
          f"- Monte Carlo (OOS): actual max DD {results['monte_carlo_oos']['actual_max_dd_pct']}%, "
          f"median {results['monte_carlo_oos']['median_max_dd_pct']}%, 5% worst {results['monte_carlo_oos']['p5_worst_max_dd_pct']}%, "
          f"chance Sharpe < 0: {results['monte_carlo_oos']['p_sharpe_below_0']}", ""]
    for s in markets:
        md += [f"- {s}: look-ahead demo (trading on tomorrow's signal) Sharpe "
               f"{per_market[s]['leaky_lookahead_sharpe']:.2f} vs honest {per_market[s]['fixed_params']['sharpe']:.2f}"]
    md += ["", "## Walk-forward folds", ""]
    for s in markets:
        md += [f"### {s}", "", fmt_table(folds_all[s]), ""]
    md += ["## Cost sensitivity (net Sharpe)", "", fmt_table(cost_df.pivot(index="slippage_ticks", columns="market",
                                                                            values="sharpe").reset_index()), ""]
    (out / "results.md").write_text("\n".join(md))
    print(json.dumps({k: results[k] for k in ["portfolio_fixed", "portfolio_walk_forward_oos",
                                              "portfolio_in_sample_best", "whites_reality_check",
                                              "deflated_sharpe", "monte_carlo_oos"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
