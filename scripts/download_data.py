"""Download free daily futures data from Yahoo Finance (run this on your own PC).

    pip install yfinance
    python scripts/download_data.py            # writes data/real/*_continuous.csv
    python scripts/run_research.py --source continuous --data-dir data/real --label real

Yahoo's ES=F / GC=F are *front-month continuous* series: they jump on roll
days and are not back-adjusted, and no individual contracts are provided. The
roll logic in fbt/data.py needs contract-level data (e.g. from Databento or
Interactive Brokers) in the format described in the README. Treat results on
Yahoo data as a first look, not a final answer.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# our micro contract -> Yahoo ticker of the full-size contract (same price)
TICKERS = {"MES": "ES=F", "MGC": "GC=F"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--out", default=str(ROOT / "data" / "real"))
    args = ap.parse_args()
    import yfinance as yf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sym, ticker in TICKERS.items():
        df = yf.download(ticker, start=args.start, auto_adjust=False, progress=False)
        if df.empty:
            raise SystemExit(f"No data returned for {ticker}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        df.index.name = "date"
        df = df.dropna()
        df.to_csv(out / f"{sym}_continuous.csv")
        print(f"{sym} <- {ticker}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")


if __name__ == "__main__":
    main()
