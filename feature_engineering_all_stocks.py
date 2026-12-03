"""Build the historical feature table used for training.

Feature definitions come from core.features so training and live prediction
always compute identical values.
"""

from pathlib import Path

import pandas as pd

from core.config import cfg
from core.features import compute_features
from core.prices import load_price_file, symbol_from_path

CLEANED_DIR = cfg.paths.cleaned
FEATURE_DIR = cfg.paths.features
START_DATE = cfg.data.feature_start

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

all_features = []

for file in sorted(CLEANED_DIR.glob("*.csv")):
    ticker = symbol_from_path(file)
    print(f"Processing {ticker}...")

    # Compute on full history first, then trim: otherwise the first year after
    # START_DATE is lost to rolling-window warm-up.
    df = compute_features(load_price_file(file))
    df = df.loc[START_DATE:].dropna()
    df["Ticker"] = ticker

    all_features.append(df)

features_df = pd.concat(all_features)
features_df.to_csv(FEATURE_DIR / "all_stock_features.csv")

print("Feature engineering completed for all stocks.")
print(f"Rows: {len(features_df):,}  |  "
      f"{features_df.index.min().date()} -> {features_df.index.max().date()}")
