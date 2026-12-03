"""The single definition of every model feature.

Both the training pipeline (feature_engineering_all_stocks.py) and live
prediction (prepare_live_features.py) call `compute_features`. Before this
module existed they each had their own copy, and they disagreed: live
volatility was not annualised and live "Trend" was a 0/1 flag instead of
the MA50/MA200 ratio the model was trained on.
"""

import numpy as np

# Original five features (kept so old and new models can be compared)
LEGACY_FEATURE_COLS = [
    "Volatility_30d",
    "Volatility_90d",
    "Momentum_6m",
    "Momentum_12m",
    "Trend",
]

# Additional well-documented equity signals. All are built from Close and
# Volume only: in older raw files Open/High/Low are unadjusted while Close is
# adjusted, so anything mixing them (e.g. a 52-week High) would be wrong.
EXTRA_FEATURE_COLS = [
    "Momentum_12_1",    # 12-month return skipping the latest month
    "Reversal_1m",      # latest 1-month return (short-term reversal)
    "Dist_52w_High",    # how far below the 52-week closing high
    "Downside_Vol_90d", # volatility of negative days only
    "Volume_Trend",     # 20-day vs 120-day average volume
    "Illiquidity",      # log Amihud: price impact per rupee traded
]

EXTENDED_FEATURE_COLS = LEGACY_FEATURE_COLS + EXTRA_FEATURE_COLS

# The set the live model uses (chosen in backtesting/compare_variants.py)
FEATURE_COLS = EXTENDED_FEATURE_COLS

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

    df["Momentum_12_1"] = close.shift(21) / close.shift(252) - 1
    df["Reversal_1m"] = close / close.shift(21) - 1
    df["Dist_52w_High"] = close / close.rolling(252).max() - 1
    df["Downside_Vol_90d"] = (
        df["Returns"].clip(upper=0).rolling(90).std() * np.sqrt(252)
    )

    if "Volume" in df.columns:
        volume = df["Volume"].where(df["Volume"] > 0)
        df["Volume_Trend"] = (
            volume.rolling(20, min_periods=15).mean()
            / volume.rolling(120, min_periods=90).mean()
        )
        rupee_volume = close * volume
        df["Illiquidity"] = np.log(
            (df["Returns"].abs() / rupee_volume).rolling(60, min_periods=45).mean() + 1e-15
        )
    else:
        df["Volume_Trend"] = np.nan
        df["Illiquidity"] = np.nan

    return df


def rank_cross_section(df, cols, date_col="Date"):
    """Replace each feature with its percentile rank among all stocks on the
    same date, centred on 0 (range -0.5 .. +0.5).

    Raw feature levels drift with the market (volatility doubles in a crash,
    momentum is high for everyone in a bull run), so a model trained on raw
    values partly learns market regimes. Ranks only say how a stock compares
    to its peers *today*, which is what stock selection needs, and they are
    identical in training and live use as long as both rank within the same
    universe.
    """
    out = df.copy()
    out[cols] = out.groupby(date_col)[cols].rank(pct=True) - 0.5
    return out
