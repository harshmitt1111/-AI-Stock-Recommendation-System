import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ============================
# PATHS
# ============================
RAW_DATA_DIR = Path("data/raw")
FEATURES_DIR = Path("data/features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================
# HELPERS
# ============================
def detect_date_column(df):
    # 1️⃣ Explicit date-like column
    for col in df.columns:
        if col.lower() in {"date", "datetime", "timestamp"}:
            return col

    # 2️⃣ Try first column as date
    first_col = df.columns[0]
    parsed = pd.to_datetime(df[first_col], errors="coerce")
    if parsed.notna().sum() > len(df) * 0.8:
        return first_col

    return None


def detect_close_column(df):
    for col in df.columns:
        if col.lower() in {"close", "adj close", "close price"}:
            return col
    return None


def load_price_history(file_path):
    df = pd.read_csv(file_path)

    date_col = detect_date_column(df)
    if date_col is None:
        raise ValueError("No DATE column found")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    close_col = detect_close_column(df)
    if close_col is None:
        raise ValueError("CLOSE column missing")

    df[close_col] = (
        df[close_col]
        .astype(str)
        .str.replace(",", "")
        .astype(float)
    )

    df = df[[date_col, close_col]]
    df.columns = ["DATE", "CLOSE"]
    df = df.sort_values("DATE")

    return df


def compute_features(df, symbol, market_date):
    df = df[df["DATE"] <= market_date]
    if len(df) < 260:
        return None

    close = df["CLOSE"]

    vol_30 = close.pct_change().rolling(30).std().iloc[-1]
    vol_90 = close.pct_change().rolling(90).std().iloc[-1]
    mom_6m = (close.iloc[-1] / close.iloc[-126]) - 1
    mom_12m = (close.iloc[-1] / close.iloc[-252]) - 1
    trend = int(mom_6m > 0)

    return {
        "DATE": market_date,
        "SYMBOL": symbol,
        "Volatility_30d": vol_30,
        "Volatility_90d": vol_90,
        "Momentum_6m": mom_6m,
        "Momentum_12m": mom_12m,
        "Trend": trend,
    }


# ============================
# MAIN
# ============================
def prepare_live_features():
    print("=" * 60)
    print("PREPARING LIVE FEATURES")
    print("=" * 60)

    valid_dfs = []

    for file in RAW_DATA_DIR.glob("*.csv"):
        try:
            df = load_price_history(file)
            valid_dfs.append(df)
        except Exception as e:
            print(f"Skipping {file.name}: {e}")

    if not valid_dfs:
        raise RuntimeError("No valid price files found")

    market_date = max(df["DATE"].max() for df in valid_dfs)
    market_date_str = market_date.strftime("%Y-%m-%d")
    print(f"Using market date: {market_date_str}")

    rows = []

    for file in RAW_DATA_DIR.glob("*.csv"):
        symbol = file.stem.replace(".NS", "")
        try:
            df = load_price_history(file)
            row = compute_features(df, symbol, market_date)
            if row:
                rows.append(row)
        except Exception as e:
            print(f"Skipping {file.name}: {e}")

    if not rows:
        raise RuntimeError("No live features generated")

    df_live = pd.DataFrame(rows).set_index("DATE")

    out_path = FEATURES_DIR / f"live_features_{market_date_str}.csv"
    df_live.to_csv(out_path)

    print("\nLive features prepared successfully!")
    print(df_live)
    print(f"\nSaved to: {out_path}")


# ============================
if __name__ == "__main__":
    prepare_live_features()
