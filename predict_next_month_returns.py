"""Predict next-month returns for every stock from the latest live features.

Output columns:
  Expected_30D_Excess_%  what the model predicts: return relative to the
                         universe average over the next ~21 trading days
  Expected_30D_Return_%  excess + the universe's long-run average monthly
                         return. The model does NOT forecast the market, so
                         this only shifts every stock by the same constant.
"""

import glob
from pathlib import Path

import pandas as pd

from core.config import cfg
from core.model import load_bundle, predict_live

FEATURES_DIR = cfg.paths.features
OUTPUT_DIR = cfg.paths.predictions


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    live_files = sorted(glob.glob(str(FEATURES_DIR / "live_features_*.csv")))
    if not live_files:
        raise FileNotFoundError("No live_features_*.csv in data/features/. "
                                "Run: python prepare_live_features.py")
    live_path = live_files[-1]
    print(f"[INFO] Using live features: {live_path}")
    df_live = pd.read_csv(live_path, parse_dates=["DATE"])

    bundle = load_bundle()
    print(f"[INFO] Model trained through {bundle['train_end'][:10]}, "
          f"target={bundle['target']}, features ranked={bundle['xs_rank']}")

    missing = [c for c in bundle["features"] if c not in df_live.columns]
    if missing:
        raise ValueError(f"Live features file is missing {missing}. "
                         "Re-run: python prepare_live_features.py")

    df = predict_live(df_live, bundle)
    df["Expected_30D_Excess_%"] = df["Expected_Excess"] * 100
    df["Expected_30D_Return_%"] = df["Expected_Return"] * 100

    df_out = (
        df[["DATE", "SYMBOL", "Expected_30D_Excess_%", "Expected_30D_Return_%"]]
        .sort_values("Expected_30D_Excess_%", ascending=False)
        .reset_index(drop=True)
    )

    market_date = df_out["DATE"].iloc[0].strftime("%Y-%m-%d")
    output_path = OUTPUT_DIR / f"return_predictions_{market_date}.csv"
    df_out.to_csv(output_path, index=False)

    print("\nNEXT ~30-DAY RETURN PREDICTIONS (top 15)\n")
    print(df_out.head(15).round(2).to_string(index=False))
    print(f"\n[OK] Saved {len(df_out)} predictions to: {output_path}")


if __name__ == "__main__":
    main()
