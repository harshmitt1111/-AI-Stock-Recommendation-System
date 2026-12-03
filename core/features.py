"""The single definition of every model feature.

Both the training pipeline (feature_engineering_all_stocks.py) and live
prediction (prepare_live_features.py) call `compute_features`. Before this
module existed they each had their own copy, and they disagreed: live
volatility was not annualised and live "Trend" was a 0/1 flag instead of
the MA50/MA200 ratio the model was trained on.
"""

import numpy as np

FEATURE_COLS = [
    "Volatility_30d",
    "Volatility_90d",
    "Momentum_6m",
    "Momentum_12m",
    "Trend",
]

# Longest look-back any feature needs (Momentum_12m)
MIN_HISTORY = 253


def compute_features(prices):
    """prices: frame with a sorted DatetimeIndex and a Close column.

    Returns a copy with Returns, MA_50, MA_200 and FEATURE_COLS added.
    Every value at row t uses only closes up to and including t.
    """
    df = prices.copy()
    close = df["Close"]

    df["Returns"] = close.pct_change()

    df["Volatility_30d"] = df["Returns"].rolling(30).std() * np.sqrt(252)
    df["Volatility_90d"] = df["Returns"].rolling(90).std() * np.sqrt(252)

    df["Momentum_6m"] = close / close.shift(126) - 1
    df["Momentum_12m"] = close / close.shift(252) - 1

    df["MA_50"] = close.rolling(50).mean()
    df["MA_200"] = close.rolling(200).mean()
    df["Trend"] = df["MA_50"] / df["MA_200"] - 1

    return df
