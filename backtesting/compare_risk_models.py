"""Choose the downside-risk model with a train / validation / hold-out split.

Protocol (fixed before looking at results):
  * Train on dates up to 2021 (minus a 21-day embargo), compare the
    variants below on 2022-2023, pick the lowest validation log loss
    (rewards honest probabilities, not just ranking).
  * `--holdout VARIANT`: retrain on data up to 2023 (minus embargo) and
    evaluate once on 2024 onwards, including a calibration table.

Usage:
    python -m backtesting.compare_risk_models
    python -m backtesting.compare_risk_models --holdout logistic
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from backtesting import walk_forward as wf
from core.risk import (
    RISK_FEATURES,
    RISK_HORIZON,
    add_market_features,
    drawdown_labels,
    make_risk_model,
)

VARIANTS = {
    "base_rate":    None,                                   # constant prediction
    "logistic_vol": ("logistic_vol", ["Volatility_30d"]),
    "logistic":     ("logistic", RISK_FEATURES),
    "boosting":     ("boosting", RISK_FEATURES),
}

TRAIN_END, VAL_START, VAL_END = "2021-12-31", "2022-01-01", "2023-12-31"
HOLDOUT_START = "2024-01-01"


def load_risk_panel():
    df, close = wf.load_panel()
    df = add_market_features(df)
    labels = drawdown_labels(close).reset_index()
    df = df.merge(labels, on=["Date", "Ticker"], how="left")
    df = df.dropna(subset=RISK_FEATURES + ["Downside_Event"])
    return df, close.index


def embargoed_end(calendar, before):
    """Last date whose label window closes before `before`."""
    i = calendar.searchsorted(pd.Timestamp(before))
    return calendar[i - RISK_HORIZON - 1]


def fit_predict(name, train, test):
    if VARIANTS[name] is None:
        return np.full(len(test), train["Downside_Event"].mean())
    kind, feats = VARIANTS[name]
    model = make_risk_model(kind).fit(train[feats], train["Downside_Event"])
    return model.predict_proba(test[feats])[:, 1]


def score(y, p):
    return {
        "Log loss": log_loss(y, p, labels=[0, 1]),
        "Brier": brier_score_loss(y, p),
        "AUC": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
        "Mean pred": p.mean(),
        "Actual rate": y.mean(),
    }


def calibration_table(y, p, bins=(0, 0.05, 0.10, 0.15, 0.20, 0.30, 1.0)):
    t = pd.DataFrame({"y": y, "p": p})
    t["bin"] = pd.cut(t["p"], bins)
    return t.groupby("bin", observed=True).agg(
        Stocks_x_days=("y", "size"), Predicted=("p", "mean"), Actual=("y", "mean")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", metavar="VARIANT")
    args = parser.parse_args()

    df, calendar = load_risk_panel()
    pd.set_option("display.float_format", "{:.4f}".format)

    if args.holdout:
        train = df[df["Date"] <= embargoed_end(calendar, HOLDOUT_START)]
        test = df[df["Date"] >= HOLDOUT_START]
        rows = {}
        for name in ["base_rate", args.holdout]:
            p = fit_predict(name, train, test)
            rows[name] = score(test["Downside_Event"].values, p)
        print(f"\nHOLD-OUT {HOLDOUT_START} -> {test['Date'].max().date()} (run once)")
        print(pd.DataFrame(rows).T)
        print(f"\nCalibration of '{args.holdout}' on hold-out:")
        print(calibration_table(test["Downside_Event"].values, p))
        return

    train = df[df["Date"] <= embargoed_end(calendar, VAL_START)]
    val = df[(df["Date"] >= VAL_START) & (df["Date"] <= embargoed_end(calendar, VAL_END))]
    print(f"Train rows {len(train):,} (to {train['Date'].max().date()}), "
          f"validation rows {len(val):,} ({VAL_START} -> {val['Date'].max().date()})")

    rows = {name: score(val["Downside_Event"].values, fit_predict(name, train, val))
            for name in VARIANTS}
    table = pd.DataFrame(rows).T
    print("\nVALIDATION 2022-2023")
    print(table)
    print(f"\nSelected by rule (lowest validation log loss): {table['Log loss'].idxmin()}")


if __name__ == "__main__":
    main()
