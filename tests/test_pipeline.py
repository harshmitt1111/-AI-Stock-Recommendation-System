"""Guards against the specific bugs fixed in this branch.

Run with:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

import backtesting.walk_forward as wf
import core.model as cm
import core.recommend as rec
import core.risk as risk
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
    prices_dir = tmp_path / "cleaned"
    for i in range(15):
        save_price_file(synthetic_prices(n_days=900, seed=i), prices_dir / f"S{i}.NS.csv")

    monkeypatch.setattr(wf, "CLEANED_DIR", prices_dir)
    monkeypatch.setattr(wf, "NIFTY_PATH", tmp_path / "missing.csv")

    df, close = wf.load_panel(prices_dir)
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


# ----------------------------------------------------------------- model

def _tiny_bundle(tmp_path, monkeypatch, n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.random((n * 20, len(cm.FEATURE_COLS))) - 0.5, columns=cm.FEATURE_COLS)
    model = cm.make_model().set_params(n_estimators=10, min_samples_leaf=5).fit(X, X.iloc[:, 0])
    path = tmp_path / "model.joblib"
    cm.save_bundle(model, market_mean_return=0.01, train_end="2025-01-01", path=path)
    return path


def test_live_prediction_uses_cross_sectional_ranks(tmp_path, monkeypatch):
    bundle = cm.load_bundle(_tiny_bundle(tmp_path, monkeypatch))
    rng = np.random.default_rng(1)
    live = pd.DataFrame(rng.normal(size=(30, len(cm.FEATURE_COLS))), columns=cm.FEATURE_COLS)

    a = cm.predict_live(live, bundle)["Expected_Excess"]
    b = cm.predict_live(live * 2 + 5, bundle)["Expected_Excess"]  # same order, new scale
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(cm.predict_live(live, bundle)["Expected_Return"], a + 0.01)


def test_model_trained_on_other_features_is_rejected(tmp_path, monkeypatch):
    path = _tiny_bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(cm, "FEATURE_COLS", cm.FEATURE_COLS[:-1])
    with pytest.raises(ValueError, match="different features"):
        cm.load_bundle(path)


# ------------------------------------------------------------------ risk

def test_drawdown_label_marks_10pct_fall_within_window():
    dates = pd.bdate_range("2024-01-01", periods=80)
    path = np.full(80, 100.0)
    path[30] = 89.0          # an 11% dip on day 30, recovered the next day
    close = pd.DataFrame({"A": path}, index=dates)
    y = risk.drawdown_labels(close).xs("A", level=1)

    assert y.iloc[9] == 1    # day 30 is within days 10..30
    assert y.iloc[8] == 0    # day 30 is 22 days after day 8: outside the window
    assert y.iloc[30] == 0   # the dip day itself compares against later prices
    # the last 21 days' outcomes are not known yet, so they get no label
    assert y.index.max() == dates[-risk.RISK_HORIZON - 1]


def test_conservative_buys_only_within_tolerance_and_holds_at_most_ten():
    n = 40
    pred = pd.Series(np.linspace(1, 0, n), index=[f"S{i}" for i in range(n)])
    prob = pd.Series(np.where(np.arange(n) % 2 == 0, 0.08, 0.25), index=pred.index)

    buys = rec.select_buys(pred, prob, "conservative")
    assert len(buys) == rec.PORTFOLIO_SIZE
    assert (prob[buys] <= rec.PROFILES["conservative"]["max_risk"]).all()
    assert list(buys) == list(pred[prob <= 0.10].nlargest(10).index)

    actions = rec.assign_actions(pred, prob, "Conservative")  # case-insensitive
    assert (actions[prob > 0.15] == "AVOID").all()             # over tolerance + margin
    assert set(actions[actions == "BUY"].index) == set(buys)

    aggressive = rec.select_buys(pred, prob, "aggressive")
    assert list(aggressive) == list(pred.nlargest(10).index)  # no risk filter


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown profile"):
        rec.get_profile("moderate")
