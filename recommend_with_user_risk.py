"""Predict each stock's downside risk from the latest live features.

prob_downside = model probability that the stock falls 10% or more below
today's close at some point in the next 21 trading days (core/risk.py).
It replaces the old score, `1 - 6-month momentum`, which was not a
probability. Profile-specific filtering now happens in
recommend_action_labels.py.
"""

from pathlib import Path

import pandas as pd

from core.config import cfg
from core.risk import load_risk_bundle, predict_risk

FEATURES_DIR = cfg.paths.features
OUTPUT_DIR = cfg.paths.predictions


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    live_files = sorted(FEATURES_DIR.glob("live_features_*.csv"))
    if not live_files:
        raise FileNotFoundError("No live features found. Run: python prepare_live_features.py")

    df = pd.read_csv(live_files[-1], parse_dates=["DATE"])
    print(f"[INFO] Using live features file: {live_files[-1].name}")

    bundle = load_risk_bundle()
    df = predict_risk(df, bundle)

    out = df[["DATE", "SYMBOL", "prob_downside", "Risk_Bucket", "Volatility_30d"]]
    out = out.sort_values("prob_downside")

    print(f"\nP(10% fall within a month), model trained through {bundle['train_end']}")
    print(out["Risk_Bucket"].value_counts().to_string())
    print(out.round(3).to_string(index=False))

    # Dated by market date (was today's date, so risk and return files from
    # the same run could carry different dates)
    market_date = df["DATE"].iloc[0].strftime("%Y-%m-%d")
    output_path = OUTPUT_DIR / f"risk_predictions_{market_date}.csv"
    out.to_csv(output_path, index=False)
    print(f"\nSaved risk predictions to: {output_path}")


if __name__ == "__main__":
    main()
