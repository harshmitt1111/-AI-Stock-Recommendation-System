"""Downside-risk model: probability of a 10% fall within the next month.

Event ("downside"): the lowest close over the next 21 trading days is at
least 10% below today's close. This replaces the old `prob_downside`, which
was `1 - 6-month momentum` and not a probability of anything.

Base rate 2015-2026 is ~13% (6% in calm years, 21% in 2020).

Model choice (backtesting/compare_risk_models.py): a logistic regression on
30-day volatility alone beat an 8-feature logistic model and gradient
boosting on 2022-2023 validation (log loss 0.360 vs 0.366 / 0.366, AUC 0.69).
On the 2024-2026 hold-out it beat the base rate (log loss 0.326 vs 0.334,
AUC 0.61); observed fall rates rose from 5.5% to 24% across its predicted
risk bands, though it overstated risk at the extremes.
"""

from pathlib import Path

import joblib
import numpy as np
from core.config import cfg
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RISK_MODEL_PATH = cfg.paths.models / "risk_model.joblib"

RISK_HORIZON = 21          # trading days
DRAWDOWN_THRESHOLD = -0.10

# Raw (not cross-sectionally ranked) values: absolute risk depends on the
# level of volatility, not just a stock's rank among its peers.
RISK_FEATURES = [
    "Volatility_30d",
    "Volatility_90d",
    "Downside_Vol_90d",
    "Dist_52w_High",
    "Momentum_6m",
    "Reversal_1m",
    "Illiquidity",
    "Market_Vol_30d",      # median Volatility_30d across the universe that day
]

# Chosen variant
RISK_MODEL_KIND = "logistic_vol"
RISK_MODEL_FEATURES = ["Volatility_30d"]

# Buckets on the predicted probability (base rate ~13%)
RISK_BUCKETS = [(0.10, "Low"), (0.20, "Medium"), (1.01, "High")]


def add_market_features(df, date_col="Date"):
    out = df.copy()
    out["Market_Vol_30d"] = out.groupby(date_col)["Volatility_30d"].transform("median")
    return out


def drawdown_labels(close, horizon=RISK_HORIZON, threshold=DRAWDOWN_THRESHOLD):
    """close: Date x Ticker prices. Returns a (Date, Ticker) Series of 1/0,
    NaN where fewer than ~3/4 of the future window exists yet."""
    c = close.ffill(limit=5)
    future_min = (
        c[::-1].rolling(horizon, min_periods=int(horizon * 0.75)).min()[::-1].shift(-1)
    )
    # require the full window to have elapsed, otherwise "no fall yet" would
    # be labelled as "no fall"
    future_min.iloc[-horizon:] = np.nan
    event = (future_min / c - 1 <= threshold).astype(float)
    event[future_min.isna() | c.isna()] = np.nan
    return event.stack().rename("Downside_Event")


def make_risk_model(kind="logistic"):
    if kind == "logistic_vol":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    if kind == "boosting":
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300,
            min_samples_leaf=200, l2_regularization=1.0, random_state=42,
        )
    raise ValueError(kind)


def risk_bucket(p):
    for upper, name in RISK_BUCKETS:
        if p < upper:
            return name
    return RISK_BUCKETS[-1][1]


def save_risk_bundle(model, kind, features, train_end, base_rate, path=RISK_MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model, "kind": kind, "features": list(features),
        "horizon": RISK_HORIZON, "threshold": DRAWDOWN_THRESHOLD,
        "train_end": str(train_end), "base_rate": float(base_rate),
    }, path)


def load_risk_bundle(path=RISK_MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python train_risk_model.py")
    return joblib.load(path)


def predict_risk(df_live, bundle, date_col="DATE"):
    """df_live: one row per stock for one date with raw feature columns."""
    df = add_market_features(df_live, date_col=date_col)
    missing = [c for c in bundle["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"Live features missing {missing}; re-run prepare_live_features.py")
    df["prob_downside"] = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    df["Risk_Bucket"] = df["prob_downside"].apply(risk_bucket)
    return df
