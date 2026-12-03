"""The return model: one definition shared by the backtest and live use.

The model predicts each stock's next-month return *relative to the universe
average* (excess return) from features ranked across stocks on each date.
Chosen by backtesting.compare_variants on 2018-2023 (mean rank IC 0.061 vs
0.025 for the previous model). On the 2024-2026 hold-out its IC was ~0, so
treat the ranking edge as unproven.

The saved bundle records the features, target and ranking it was trained
with, so a live run with a different feature set fails loudly instead of
producing silent nonsense.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from core.config import cfg
from core.features import FEATURE_COLS, rank_cross_section

MODEL_PATH = cfg.paths.models / "return_model.joblib"

HORIZON = 21          # trading days ahead the model predicts
TRAIN_STRIDE = 5      # train on every 5th date: neighbouring dates have ~95%
                      # overlapping 21-day targets, so they add fit time but
                      # little information
TARGET = "excess"     # see backtesting.walk_forward.TARGETS
XS_RANK = True


def make_model():
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=100,
        n_jobs=-1,
        random_state=42,
    )


def save_bundle(model, market_mean_return, train_end, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "features": list(FEATURE_COLS),
        "target": TARGET,
        "xs_rank": XS_RANK,
        "horizon": HORIZON,
        # long-run average 21-day return of the universe, used to turn a
        # predicted excess return into an (approximate) absolute one
        "market_mean_return": float(market_mean_return),
        "train_end": str(train_end),
    }, path)


def load_bundle(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Train it first: python regressor/train_model_regressor.py"
        )
    bundle = joblib.load(path)
    if bundle["features"] != list(FEATURE_COLS):
        raise ValueError(
            "Saved model was trained on different features than core.features.FEATURE_COLS.\n"
            f"  model : {bundle['features']}\n  code  : {list(FEATURE_COLS)}\n"
            "Retrain: python regressor/train_model_regressor.py"
        )
    return bundle


def predict_live(df_live, bundle):
    """df_live: one row per stock for a single date, raw feature columns.

    Returns a copy with Expected_Excess and Expected_Return (both decimals).
    Features are ranked within this cross-section exactly as in training.
    """
    df = df_live.copy()
    X = df[bundle["features"]]
    if bundle["xs_rank"]:
        X = X.rank(pct=True) - 0.5
    df["Expected_Excess"] = bundle["model"].predict(X)
    df["Expected_Return"] = df["Expected_Excess"] + bundle["market_mean_return"]
    return df
