import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

import pandas as pd

from core.config import cfg

INPUT_PATH = cfg.paths.features / "all_stock_features.csv"
OUTPUT_PATH = cfg.paths.features / "all_stock_labeled_regression.csv"

print("🔹 Loading historical features...")

df = pd.read_csv(INPUT_PATH)

# -------------------------------------------------
# FIX DATE COLUMN
# -------------------------------------------------
if "DATE" in df.columns:
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")

elif "Date" in df.columns:
    df.rename(columns={"Date": "DATE"}, inplace=True)
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")

elif "TIMESTAMP" in df.columns:
    df.rename(columns={"TIMESTAMP": "DATE"}, inplace=True)
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")

else:
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    df.rename(columns={df.columns[0]: "DATE"}, inplace=True)

df = df.dropna(subset=["DATE"])

# -------------------------------------------------
# FIX SYMBOL COLUMN
# -------------------------------------------------
if "SYMBOL" in df.columns:
    pass
elif "symbol" in df.columns:
    df.rename(columns={"symbol": "SYMBOL"}, inplace=True)
elif "TICKER" in df.columns:
    df.rename(columns={"TICKER": "SYMBOL"}, inplace=True)
elif "Ticker" in df.columns:
    df.rename(columns={"Ticker": "SYMBOL"}, inplace=True)
else:
    raise ValueError("❌ No SYMBOL / TICKER column found")

df["SYMBOL"] = df["SYMBOL"].astype(str).str.upper()

# -------------------------------------------------
# FIX CLOSE PRICE COLUMN (IMPORTANT)
# -------------------------------------------------
if "CLOSE" in df.columns:
    pass
elif "CLOSE_PRICE" in df.columns:
    df.rename(columns={"CLOSE_PRICE": "CLOSE"}, inplace=True)
elif "CLOSE_PR" in df.columns:
    df.rename(columns={"CLOSE_PR": "CLOSE"}, inplace=True)
elif "Close" in df.columns:
    df.rename(columns={"Close": "CLOSE"}, inplace=True)
elif "LAST_PRICE" in df.columns:
    df.rename(columns={"LAST_PRICE": "CLOSE"}, inplace=True)
else:
    raise ValueError("❌ No CLOSE price column found – required for regression")

df["CLOSE"] = pd.to_numeric(df["CLOSE"], errors="coerce")
df = df.dropna(subset=["CLOSE"])

# -------------------------------------------------
# SORT DATA
# -------------------------------------------------
df = df.sort_values(["SYMBOL", "DATE"])

# -------------------------------------------------
# CREATE REGRESSION TARGET (1-MONTH RETURN)
# -------------------------------------------------
df["Target_1M_Return"] = (
    df.groupby("SYMBOL")["CLOSE"].shift(-21) / df["CLOSE"]
) - 1

df = df.dropna(subset=["Target_1M_Return"])

# Excess return vs the universe average on the same date. Most of a stock's
# monthly return is the whole market moving, which stock features cannot
# predict; removing it leaves the part that stock selection is about.
df["Target_1M_Excess"] = (
    df["Target_1M_Return"] - df.groupby("DATE")["Target_1M_Return"].transform("mean")
)

# -------------------------------------------------
# SAVE OUTPUT
# -------------------------------------------------
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("✅ Regression labels created successfully")
print(f"📁 Saved to: {OUTPUT_PATH}")
