"""Compute today's feature row for every stock, for live prediction.

Uses exactly the same core.features.compute_features as training. Previously
this file had its own feature code which (a) did not annualise volatility and
(b) defined Trend as a 0/1 momentum flag, so the model saw inputs on a
completely different scale from what it was trained on.
"""

from pathlib import Path

import pandas as pd

from core.config import cfg
from core.features import FEATURE_COLS, MIN_HISTORY, compute_features
from core.prices import load_price_file, symbol_from_path

CLEANED_DIR = cfg.paths.cleaned
FEATURES_DIR = cfg.paths.features
# A stock whose last price is older than this (calendar days) relative to the
# market date is skipped rather than given stale features.
MAX_STALENESS_DAYS = 5
# Fraction of stocks that must have a price on the chosen market date
MIN_COVERAGE = 0.8


def prepare_live_features():
    print("=" * 60)
    print("PREPARING LIVE FEATURES")
    print("=" * 60)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    prices = {}
    for file in sorted(CLEANED_DIR.glob("*.csv")):
        try:
            prices[symbol_from_path(file)] = load_price_file(file)
        except Exception as e:
            print(f"Skipping {file.name}: {e}")

    if not prices:
        raise RuntimeError(f"No valid price files in {CLEANED_DIR}")

    # Latest date that most of the universe has a price for. Using the max
    # would let one freshly-updated file mark every other stock as stale.
    last_dates = pd.Series({s: df.index.max() for s, df in prices.items()})
    market_date = last_dates.quantile(1 - MIN_COVERAGE, interpolation="lower")
    print(f"Using market date: {market_date.date()} "
          f"({(last_dates >= market_date).mean():.0%} of stocks have it)")

    rows = []
    for symbol, df in prices.items():
        df = df.loc[:market_date]
        if df.empty:
            continue
        last = df.index.max()
        if (market_date - last).days > MAX_STALENESS_DAYS:
            print(f"Skipping {symbol}: last price {last.date()} is stale")
            continue
        if len(df) < MIN_HISTORY:
            print(f"Skipping {symbol}: only {len(df)} rows of history")
            continue

        latest = compute_features(df).iloc[-1]
        if latest[FEATURE_COLS].isna().any():
            print(f"Skipping {symbol}: incomplete features")
            continue

        rows.append({
            "DATE": market_date,
            "SYMBOL": symbol.replace(".NS", ""),
            "PRICE_DATE": last,
            **latest[FEATURE_COLS].to_dict(),
        })

    if not rows:
        raise RuntimeError("No live features generated")

    df_live = pd.DataFrame(rows).set_index("DATE")
    out_path = FEATURES_DIR / f"live_features_{market_date:%Y-%m-%d}.csv"
    df_live.to_csv(out_path)

    print(f"\nLive features prepared for {len(df_live)} stocks")
    print(df_live[FEATURE_COLS].describe().loc[["mean", "min", "max"]].round(3))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    prepare_live_features()
