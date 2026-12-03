"""Download daily prices for the universe into data/raw/<SYMBOL>.csv.

Design notes (both fix bugs in the previous version):

* Tickers are fetched one at a time instead of yf.download from 10 threads.
  yfinance keeps per-call results in shared global state, so concurrent calls
  mixed tickers: ITC/SBIN/LT ended up with AXISBANK's prices appended.
  Sequential fetching is also far less likely to be rate-limited (HTTP 429).

* Full history is re-downloaded every run instead of appending new rows.
  With auto_adjust=True every new dividend/split rescales *all* past prices,
  so appending fresh rows onto an old adjusted series creates a fake jump.
  ~100 stocks x 10 years is a few MB, so this is cheap.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from core.config import cfg
from core.prices import PRICE_COLS, save_price_file

DATA_FOLDER = cfg.paths.raw
UNIVERSE_FILE = cfg.paths.universe
START_DATE = cfg.data.download_start


def load_universe(path=UNIVERSE_FILE):
    return pd.read_csv(path).iloc[:, 0].dropna().str.strip().tolist()


def fetch_one(symbol, start):
    df = yf.Ticker(symbol).history(start=start, auto_adjust=True)
    if df.empty:
        return df
    df.index = df.index.tz_localize(None).normalize()
    return df[[c for c in PRICE_COLS if c in df.columns]].dropna(subset=["Close"])


def download(symbols, start=START_DATE, out_dir=DATA_FOLDER, pause=0.5):
    print(f"Downloading {len(symbols)} symbols from {start}...")
    saved, failed = [], []

    for i, symbol in enumerate(symbols, 1):
        try:
            df = fetch_one(symbol, start)
        except Exception as e:
            print(f"[{i}/{len(symbols)}] {symbol}: error {e}")
            failed.append(symbol)
            continue

        if df.empty:
            print(f"[{i}/{len(symbols)}] {symbol}: no data")
            failed.append(symbol)
        else:
            save_price_file(df, Path(out_dir) / f"{symbol}.csv")
            saved.append(symbol)
            print(f"[{i}/{len(symbols)}] {symbol}: {len(df)} rows "
                  f"-> {df.index.max().date()}")
        time.sleep(pause)

    print(f"\nSaved {len(saved)} files to {out_dir}")
    if failed:
        print(f"No data for {len(failed)} symbols (delisted or renamed?): {failed}")
    return saved, failed


def download_benchmark(symbol=None, path=None, start=None):
    """Nifty 50 index prices, used only as a backtest benchmark."""
    symbol = symbol or cfg.data.benchmark_symbol
    path = Path(path or cfg.paths.benchmark)
    df = fetch_one(symbol, start or "2010-01-01")
    if df.empty:
        print(f"Benchmark {symbol}: no data")
        return
    save_price_file(df, path)
    print(f"Benchmark {symbol}: {len(df)} rows -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--out", default=str(DATA_FOLDER))
    parser.add_argument("--symbols", nargs="*",
                        help="Override the universe file, e.g. --symbols TCS.NS INFY.NS")
    args = parser.parse_args()

    download(args.symbols or load_universe(), start=args.start, out_dir=args.out)
    if not args.symbols:
        download_benchmark()
