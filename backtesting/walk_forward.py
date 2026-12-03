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

from backtesting.performance_metrics import (
    compute_metrics,
    format_metrics,
    relative_metrics,
)
from core.config import cfg
from core.features import FEATURE_COLS, compute_features, rank_cross_section
from core.model import HORIZON, TARGET, TRAIN_STRIDE, XS_RANK, make_model
from core.prices import load_price_file, symbol_from_path
from core.recommend import PORTFOLIO_SIZE, select_buys
from core.risk import RISK_MODEL_FEATURES, RISK_MODEL_KIND, drawdown_labels, make_risk_model

CLEANED_DIR = cfg.paths.cleaned
FEATURE_START = cfg.data.feature_start
MIN_COVERAGE = 0.5  # share of stocks that must have a price on a date
NIFTY_PATH = cfg.paths.benchmark
OUT_DIR = cfg.paths.backtests


TARGETS = {
    "raw": "Fwd_Return",      # next-month return
    "excess": "Fwd_Excess",   # next-month return minus that date's universe average
    "rank": "Fwd_Rank",       # percentile rank of next-month return on that date
}


def load_panel(prices_dir=None, start=FEATURE_START):
    """Build the (Date, Ticker) feature panel straight from cleaned prices.

    Features are computed on each stock's full history and only then trimmed
    to `start`, so rolling windows are warm on the first day.
    """
    frames = []
    for file in sorted(Path(prices_dir or CLEANED_DIR).glob("*.csv")):
        f = compute_features(load_price_file(file)).loc[start:]
        frames.append(f.assign(Ticker=symbol_from_path(file)))
    df = pd.concat(frames)
    df.index.name = "Date"
    df = df.reset_index()

    close = df.pivot(index="Date", columns="Ticker", values="Close").sort_index()

    # Keep only dates most of the universe traded on. A few files that were
    # updated later would otherwise extend the calendar past everyone else's
    # data, and the final period would treat the missing prices as 0% returns.
    coverage = close.notna().sum(axis=1) / close.notna().any().sum()
    close = close[coverage >= MIN_COVERAGE]
    df = df[df["Date"].isin(close.index)]

    # Training target: forward HORIZON-day return, computed on the shared
    # trading calendar so "21 days ahead" means the same thing for every stock
    fwd = close.shift(-HORIZON) / close - 1
    fwd = fwd.stack().rename("Fwd_Return").reset_index()
    df = df.merge(fwd, on=["Date", "Ticker"], how="left")

    # Cross-sectional targets: remove the part of each return that is just
    # "the whole market moved", which no stock-level feature can predict
    by_date = df.groupby("Date")["Fwd_Return"]
    df["Fwd_Excess"] = df["Fwd_Return"] - by_date.transform("mean")
    df["Fwd_Rank"] = by_date.rank(pct=True) - 0.5

    return df, close


def month_starts(calendar, start, end):
    cal = calendar[(calendar >= start) & (calendar <= end)]
    s = pd.Series(cal, index=cal)
    return list(s.groupby([cal.year, cal.month]).first())


def turnover(new_w, old_w):
    names = new_w.index.union(old_w.index)
    return (new_w.reindex(names, fill_value=0) - old_w.reindex(names, fill_value=0)).abs().sum()


def drift(weights, returns):
    """Weights after one holding period of price moves. Any weight not
    allocated to stocks is cash, which earns 0."""
    grown = weights * (1 + returns.reindex(weights.index).fillna(0))
    total = grown.sum() + (1 - weights.sum())
    return grown / total if total > 0 else grown


def run(start="2018-01-01", top_n=10, cost_bps=25.0, retrain_months=6,
        end=None, features=None, target=TARGET, xs_rank=XS_RANK, panel=None,
        verbose=True, profile=None):
    """end: last rebalance date to evaluate (training data is never cut).
    profile: if set, hold exactly the stocks core.recommend would label BUY
    for that profile (variable count, cash if none) instead of the top_n.
    features: feature columns (default core.features.FEATURE_COLS).
    target: one of TARGETS.  xs_rank: rank features across stocks per date.
    panel: pre-loaded (df, close) from load_panel, to avoid reloading."""
    features = list(features or FEATURE_COLS)
    target_col = TARGETS[target]
    df, close = panel if panel is not None else load_panel()
    df = df.dropna(subset=features)

    risk_cols = [f"risk_{c}" for c in RISK_MODEL_FEATURES]
    if profile:
        # The risk model uses raw (unranked) values, so keep a copy before ranking
        df = df.merge(drawdown_labels(close).reset_index(), on=["Date", "Ticker"], how="left")
        df[risk_cols] = df[RISK_MODEL_FEATURES].to_numpy()

    if xs_rank:
        df = rank_cross_section(df, features)
    exit_close = close.ffill()  # a stock that stops trading exits at its last price
    calendar = close.index

    nifty = load_price_file(NIFTY_PATH)["Close"] if NIFTY_PATH.exists() else None

    last = pd.Timestamp(end) if end else calendar[-1]
    # include the first rebalance after `end` so the last period has an exit
    rebal = month_starts(calendar, pd.Timestamp(start), calendar[-1])
    rebal = [d for d in rebal if d <= last] + [d for d in rebal if d > last][:1]
    cost = cost_bps / 1e4

    model, months_since_fit = None, retrain_months
    w_model, w_mom = pd.Series(dtype=float), pd.Series(dtype=float)
    rows, picks_log = [], []

    for t, t_next in zip(rebal[:-1], rebal[1:]):
        i = calendar.get_loc(t)

        today = df[df["Date"] == t].set_index("Ticker")
        if len(today) < top_n:
            continue

        # ---- 1. (Re)train on labels known at t --------------------------
        if months_since_fit >= retrain_months:
            label_cutoff = calendar[i - HORIZON]
            train_dates = calendar[: calendar.get_loc(label_cutoff) + 1 : TRAIN_STRIDE]
            train = df[df["Date"].isin(train_dates)].dropna(subset=[target_col])
            model = make_model().fit(train[features], train[target_col])
            if profile:
                known = df[(df["Date"] <= label_cutoff)].dropna(subset=["Downside_Event"])
                risk_model = make_risk_model(RISK_MODEL_KIND).fit(
                    known[risk_cols], known["Downside_Event"])
            months_since_fit = 0
            if verbose:
                print(f"{t.date()}  retrained on {len(train):,} rows "
                  f"(labels known up to {label_cutoff.date()})")
        months_since_fit += 1

        # ---- 2. Predict on today's cross-section -----------------------
        today["Pred"] = model.predict(today[features])

        # Realised return from t to the next rebalance date
        realised = (exit_close.loc[t_next, today.index] / close.loc[t, today.index] - 1).dropna()
        today = today.loc[realised.index]

        # ---- 3. Build portfolios ---------------------------------------
        if profile:
            today["Prob"] = risk_model.predict_proba(today[risk_cols])[:, 1]
            model_picks = select_buys(today["Pred"], today["Prob"], profile)
        else:
            model_picks = today["Pred"].nlargest(top_n).index
        mom_picks = today["Momentum_12m"].nlargest(top_n).index

        # profiles: 1/PORTFOLIO_SIZE per stock, unfilled slots in cash
        slot = 1 / PORTFOLIO_SIZE if profile else 1 / max(len(model_picks), 1)
        new_model = pd.Series(slot, index=model_picks)
        new_mom = pd.Series(1 / top_n, index=mom_picks)

        # ---- 4. Returns net of costs -----------------------------------
        to_model = turnover(new_model, w_model)
        to_mom = turnover(new_mom, w_mom)
        r_model = (new_model * realised[model_picks]).sum() - cost * to_model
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
            "N_Picks": len(model_picks),
            **({"Pick_Pred_Risk": today.loc[model_picks, "Prob"].mean(),
                "Pick_Fall_Rate": today.loc[model_picks, "Downside_Event"].mean()}
               if profile else {}),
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
    bt = cfg.backtest
    parser.add_argument("--start", default=bt.start)
    parser.add_argument("--top-n", type=int, default=bt.top_n)
    parser.add_argument("--cost-bps", type=float, default=bt.cost_bps,
                        help="cost per side in basis points (STT+brokerage+slippage)")
    parser.add_argument("--retrain-months", type=int, default=bt.retrain_months)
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
