"""Walk-forward backtest of the return-prediction model.

At every monthly rebalance date t:

1. Train on rows whose 21-day forward return was *already known* at t
   (row date <= t - 21 trading days). This embargo keeps the label window
   from overlapping the test period.
2. Predict every stock's forward return from its features at t.
3. Hold the top-N predictions equally weighted until the next rebalance.
4. Charge transaction costs on the weight that actually changed.

The same picks are compared against:
  * a 12-month momentum rule (top-N by Momentum_12m, no ML): does the model
    add anything over a one-line sort?
  * equal-weight of every stock in the universe: does stock selection help?
  * the Nifty 50 index.

Caveat: the universe is today's Nifty-100 list, so stocks that dropped out
after 2015 are missing (survivorship bias). Results are optimistic.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

from backtesting.performance_metrics import (
    compute_metrics,
    format_metrics,
    relative_metrics,
)
from core.features import FEATURE_COLS
from core.prices import load_price_file

FEATURES_PATH = Path("data/features/all_stock_features.csv")
NIFTY_PATH = Path("regime/regime_dataset.csv")
OUT_DIR = Path("data/backtests")

HORIZON = 21          # trading days the model predicts ahead (training target)
TRAIN_STRIDE = 5      # use every 5th day for training: neighbouring days have
                      # ~95% overlapping 21-day targets, so they add little
                      # information but a lot of fit time


def make_model():
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=100,
        n_jobs=-1,
        random_state=42,
    )


def load_panel(path=None):
    df = pd.read_csv(path or FEATURES_PATH, index_col=0, parse_dates=True)
    df.index.name = "Date"
    df = df.reset_index()

    close = df.pivot(index="Date", columns="Ticker", values="Close").sort_index()

    # Training target: forward HORIZON-day return, computed on the shared
    # trading calendar so "21 days ahead" means the same thing for every stock
    fwd = close.shift(-HORIZON) / close - 1
    fwd = fwd.stack().rename("Fwd_Return").reset_index()
    df = df.merge(fwd, on=["Date", "Ticker"], how="left")

    return df, close


def month_starts(calendar, start, end):
    cal = calendar[(calendar >= start) & (calendar <= end)]
    s = pd.Series(cal, index=cal)
    return list(s.groupby([cal.year, cal.month]).first())


def turnover(new_w, old_w):
    names = new_w.index.union(old_w.index)
    return (new_w.reindex(names, fill_value=0) - old_w.reindex(names, fill_value=0)).abs().sum()


def drift(weights, returns):
    """Weights after one holding period of price moves."""
    grown = weights * (1 + returns.reindex(weights.index).fillna(0))
    return grown / grown.sum() if grown.sum() > 0 else grown


def run(start="2018-01-01", top_n=10, cost_bps=25.0, retrain_months=6):
    df, close = load_panel()
    exit_close = close.ffill()  # a stock that stops trading exits at its last price
    calendar = close.index

    nifty = load_price_file(NIFTY_PATH)["Close"] if NIFTY_PATH.exists() else None

    rebal = month_starts(calendar, pd.Timestamp(start), calendar[-1])
    cost = cost_bps / 1e4

    model, months_since_fit = None, retrain_months
    w_model, w_mom = pd.Series(dtype=float), pd.Series(dtype=float)
    rows, picks_log = [], []

    for t, t_next in zip(rebal[:-1], rebal[1:]):
        i = calendar.get_loc(t)

        # ---- 1. (Re)train on labels known at t --------------------------
        if months_since_fit >= retrain_months:
            label_cutoff = calendar[i - HORIZON]
            train_dates = calendar[: calendar.get_loc(label_cutoff) + 1 : TRAIN_STRIDE]
            train = df[df["Date"].isin(train_dates)].dropna(subset=FEATURE_COLS + ["Fwd_Return"])
            model = make_model().fit(train[FEATURE_COLS], train["Fwd_Return"])
            months_since_fit = 0
            print(f"{t.date()}  retrained on {len(train):,} rows "
                  f"(labels known up to {label_cutoff.date()})")
        months_since_fit += 1

        # ---- 2. Predict on today's cross-section -----------------------
        today = df[df["Date"] == t].dropna(subset=FEATURE_COLS).set_index("Ticker")
        if len(today) < top_n:
            continue
        today["Pred"] = model.predict(today[FEATURE_COLS])

        # Realised return from t to the next rebalance date
        realised = (exit_close.loc[t_next, today.index] / close.loc[t, today.index] - 1).dropna()
        today = today.loc[realised.index]

        # ---- 3. Build portfolios ---------------------------------------
        model_picks = today["Pred"].nlargest(top_n).index
        mom_picks = today["Momentum_12m"].nlargest(top_n).index

        new_model = pd.Series(1 / top_n, index=model_picks)
        new_mom = pd.Series(1 / top_n, index=mom_picks)

        # ---- 4. Returns net of costs -----------------------------------
        to_model = turnover(new_model, w_model)
        to_mom = turnover(new_mom, w_mom)
        r_model = realised[model_picks].mean() - cost * to_model
        r_mom = realised[mom_picks].mean() - cost * to_mom

        w_model = drift(new_model, realised)
        w_mom = drift(new_mom, realised)

        ic = spearmanr(today["Pred"], realised).statistic

        r_nifty = np.nan
        if nifty is not None:
            n0, n1 = nifty.asof(t), nifty.asof(t_next)
            r_nifty = n1 / n0 - 1

        rows.append({
            "Date": t, "Exit": t_next,
            "Model": r_model, "Momentum_12m": r_mom,
            "EqualWeight_Universe": realised.mean(), "Nifty50": r_nifty,
            "Turnover": to_model, "IC": ic, "Universe_Size": len(today),
        })
        picks_log.extend(
            {"Date": t, "Ticker": s, "Pred": today.at[s, "Pred"], "Realised": realised[s]}
            for s in model_picks
        )

    return pd.DataFrame(rows).set_index("Date"), pd.DataFrame(picks_log)


def report(results, top_n, cost_bps):
    strategies = ["Model", "Momentum_12m", "EqualWeight_Universe", "Nifty50"]
    lines = [
        "WALK-FORWARD BACKTEST",
        f"Period      : {results.index[0].date()} -> {results['Exit'].iloc[-1].date()} "
        f"({len(results)} monthly rebalances)",
        f"Portfolio   : top {top_n}, equal weight, {cost_bps:.0f} bps cost per side",
        f"Avg universe: {results['Universe_Size'].mean():.0f} stocks",
        "Caveat      : survivorship bias (today's index members only)",
        "",
    ]
    for s in strategies:
        if results[s].notna().sum() > 1:
            lines += [f"[{s}]", format_metrics(compute_metrics(results[s])), ""]

    ic = results["IC"].dropna()
    lines += [
        "[Model vs EqualWeight_Universe]",
        format_metrics(relative_metrics(results["Model"], results["EqualWeight_Universe"])),
        "",
        "[Model vs Momentum_12m]",
        format_metrics(relative_metrics(results["Model"], results["Momentum_12m"])),
        "",
        "[Prediction quality]",
        format_metrics({
            "Mean IC": ic.mean(),
            "IC t-stat": ic.mean() / ic.std() * np.sqrt(len(ic)),
            "IC > 0 %": (ic > 0).mean(),
            "Avg Turnover": results["Turnover"].mean(),
        }),
    ]
    return "\n".join(lines)


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for col in ["Model", "Momentum_12m", "EqualWeight_Universe", "Nifty50"]:
        if results[col].notna().any():
            curve = (1 + results[col].fillna(0)).cumprod()
            curve.index = results["Exit"]
            ax.plot(curve.index, curve.values, label=col, linewidth=2 if col == "Model" else 1.2)
    ax.set_yscale("log")
    ax.set_title("Walk-forward growth of 1 (log scale, net of costs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--cost-bps", type=float, default=25.0,
                        help="cost per side in basis points (STT+brokerage+slippage)")
    parser.add_argument("--retrain-months", type=int, default=6)
    args = parser.parse_args()

    results, picks = run(args.start, args.top_n, args.cost_bps, args.retrain_months)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / "walk_forward_returns.csv")
    picks.to_csv(OUT_DIR / "walk_forward_picks.csv", index=False)
    text = report(results, args.top_n, args.cost_bps)
    (OUT_DIR / "walk_forward_metrics.txt").write_text(text + "\n")
    plot(results, OUT_DIR / "walk_forward_equity.png")

    print("\n" + text)
    print(f"\nSaved to {OUT_DIR}/walk_forward_*.csv|txt|png")


if __name__ == "__main__":
    main()
