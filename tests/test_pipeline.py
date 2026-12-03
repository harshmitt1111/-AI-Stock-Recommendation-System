"""Guards against the specific bugs fixed in this branch.

Run with:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

import backtesting.walk_forward as wf
import prepare_live_features as live
from core.features import FEATURE_COLS, compute_features
from core.prices import load_price_file, save_price_file


def synthetic_prices(n_days=600, seed=0, start="2018-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n_days)))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99,
         "Close": close, "Volume": 1000},
        index=pd.DatetimeIndex(dates, name="Date"),
    )


# ---------------------------------------------------------------- loader

def test_loads_flat_file(tmp_path):
    path = tmp_path / "A.NS.csv"
    path.write_text("Date,Close,High,Low,Open,Volume\n"
                    "2024-01-02,10,11,9,10,100\n2024-01-01,9,10,8,9,100\n")
    df = load_price_file(path)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02"]
    assert df["Close"].tolist() == [9, 10]


def test_loads_yfinance_three_row_header(tmp_path):
    path = tmp_path / "TCS.NS.csv"
    path.write_text("Price,Close,High,Low,Open,Volume\n"
                    "Ticker,TCS.NS,TCS.NS,TCS.NS,TCS.NS,TCS.NS\n"
                    "Date,,,,,\n"
                    "2024-01-01,10,11,9,10,100\n")
    df = load_price_file(path)
    assert len(df) == 1 and df["Close"].iloc[0] == 10


def test_drops_rows_and_columns_from_other_tickers(tmp_path):
    # Shape produced by the old threaded downloader: ITC's file with
    # AXISBANK's prices appended in tuple-named columns on date-less rows.
    path = tmp_path / "ITC.NS.csv"
    path.write_text(
        "Date,Adj Close,Close,High,Low,Open,Volume,"
        "\"('Close', 'AXISBANK.NS')\",\"('Volume', 'AXISBANK.NS')\"\n"
        ",ITC.NS,ITC.NS,ITC.NS,ITC.NS,ITC.NS,ITC.NS,,\n"
        "2024-01-01,95,100,101,99,100,5,,\n"
        ",,,,,,,1100,7\n"
    )
    df = load_price_file(path)
    assert len(df) == 1
    assert not any("(" in c for c in df.columns)
    assert df["Close"].iloc[0] == 95  # adjusted close preferred


# -------------------------------------------------------------- features

def test_features_use_no_future_data():
    prices = synthetic_prices()
    full = compute_features(prices)
    for t in [300, 450, 599]:
        truncated = compute_features(prices.iloc[: t + 1]).iloc[-1]
        pd.testing.assert_series_equal(
            truncated[FEATURE_COLS], full.iloc[t][FEATURE_COLS], check_names=False
        )


def test_live_features_match_training_features(tmp_path, monkeypatch):
    cleaned = tmp_path / "cleaned"
    for i, sym in enumerate(["AAA.NS", "BBB.NS", "CCC.NS"]):
        save_price_file(synthetic_prices(seed=i), cleaned / f"{sym}.csv")

    monkeypatch.setattr(live, "CLEANED_DIR", cleaned)
    monkeypatch.setattr(live, "FEATURES_DIR", tmp_path / "features")
    live.prepare_live_features()

    out = pd.read_csv(next((tmp_path / "features").glob("live_features_*.csv")))
    for i, sym in enumerate(["AAA", "BBB", "CCC"]):
        expected = compute_features(synthetic_prices(seed=i)).iloc[-1][FEATURE_COLS]
        got = out.set_index("SYMBOL").loc[sym, FEATURE_COLS]
        np.testing.assert_allclose(got.astype(float), expected.astype(float))

    # Volatility must be annualised (the old live code was ~16x too small)
    assert out["Volatility_30d"].between(0.1, 0.5).all()


# -------------------------------------------------------------- backtest

def test_backtest_never_trains_on_unrealised_labels(tmp_path, monkeypatch):
    frames = []
    for i in range(15):
        f = compute_features(synthetic_prices(n_days=900, seed=i)).dropna()
        f["Ticker"] = f"S{i}"
        frames.append(f)
    features_path = tmp_path / "features.csv"
    pd.concat(frames).to_csv(features_path)

    monkeypatch.setattr(wf, "FEATURES_PATH", features_path)
    monkeypatch.setattr(wf, "NIFTY_PATH", tmp_path / "missing.csv")

    df, close = wf.load_panel(features_path)
    calendar = close.index
    fits = []

    class SpyModel:
        def fit(self, X, y):
            fits.append(df.loc[X.index, "Date"].max())
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(wf, "make_model", SpyModel)
    results, _ = wf.run(start="2019-06-01", top_n=3, retrain_months=1)

    assert len(fits) == len(results) > 5
    for rebalance_date, last_train_date in zip(results.index, fits):
        i = calendar.get_loc(rebalance_date)
        # the label of the last training row must end on or before the rebalance date
        assert calendar.get_loc(last_train_date) + wf.HORIZON <= i
