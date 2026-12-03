"""Train the live return model (definition in core/model.py).

1. Evaluate: train on data up to TEST_START minus a 21-trading-day embargo
   (so no training label overlaps the test period), then report ranking
   quality on TEST_START onwards. MAE alone says nothing about stock
   selection; rank IC does.
2. Refit on *all* labelled data and save that model for live use. The
   previous version saved the model trained only up to 2021.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core.config import cfg
from core.features import FEATURE_COLS, rank_cross_section
from core.model import HORIZON, MODEL_PATH, TRAIN_STRIDE, XS_RANK, make_model, save_bundle

DATA_PATH = cfg.paths.features / "all_stock_labeled_regression.csv"
TARGET_COL = "Target_1M_Excess"
TEST_START = pd.Timestamp("2022-01-01")


def stride(df, dates):
    return df[df["DATE"].isin(dates[::TRAIN_STRIDE])]


print("Loading regression dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["DATE"])
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL, "Target_1M_Return"]).sort_values("DATE")
if XS_RANK:
    df = rank_cross_section(df, FEATURE_COLS, date_col="DATE")

dates = pd.DatetimeIndex(sorted(df["DATE"].unique()))

# ---------------------------------------------------------------- evaluate
test_idx = dates.searchsorted(TEST_START)
train_end = dates[test_idx - HORIZON - 1]
train = stride(df[df["DATE"] <= train_end], dates)
test = df[df["DATE"] >= TEST_START].copy()

model = make_model().fit(train[FEATURE_COLS], train[TARGET_COL])
test["Pred"] = model.predict(test[FEATURE_COLS])

# Only score non-overlapping months, so the IC t-stat is not inflated
month_starts = test.groupby(test["DATE"].dt.to_period("M"))["DATE"].min()
monthly = test[test["DATE"].isin(month_starts)]
ic = monthly.groupby("DATE").apply(
    lambda g: spearmanr(g["Pred"], g["Target_1M_Return"]).statistic
)


def decile_spread(g):
    q = pd.qcut(g["Pred"].rank(method="first"), 10, labels=False)
    return g.loc[q == 9, "Target_1M_Return"].mean() - g.loc[q == 0, "Target_1M_Return"].mean()


spread = monthly.groupby("DATE").apply(decile_spread)

print(f"\nEVALUATION  train <= {train_end.date()} (embargo {HORIZON}d)  |  "
      f"test {TEST_START.date()} -> {dates[-1].date()}")
print(f"  Train rows               : {len(train):,}")
print(f"  Mean rank IC (monthly)   : {ic.mean():.3f}  (t = {ic.mean() / ic.std() * np.sqrt(len(ic)):.2f}, "
      f"{len(ic)} months)")
print(f"  IC > 0                   : {(ic > 0).mean():.0%}")
print(f"  Top - bottom decile / mo : {spread.mean():.2%}")

# ---------------------------------------------------------------- final fit
final_train = stride(df, dates)
final = make_model().fit(final_train[FEATURE_COLS], final_train[TARGET_COL])

# Long-run average 21-day universe return, added back to excess predictions
market_mean = df.groupby("DATE")["Target_1M_Return"].mean().mean()
save_bundle(final, market_mean, train_end=dates[-1])

print(f"\nFinal model trained on {len(final_train):,} rows through {dates[-1].date()}")
print(f"Universe mean 21-day return: {market_mean:.2%}")
print(f"Saved: {MODEL_PATH}")
