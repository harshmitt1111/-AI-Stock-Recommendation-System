"""Backtest each risk profile's BUY list (rules in core/recommend.py).

This checks that the profiles do what they claim (conservative = less
risk), and that the predicted chance of a 10% fall matches how often the
bought stocks actually fell 10%. Thresholds were fixed beforehand and are
not tuned on these results.

Usage:
    python -m backtesting.compare_profiles
"""

import pandas as pd

from backtesting import walk_forward as wf
from backtesting.performance_metrics import compute_metrics
from core.recommend import PROFILES


def main(start="2018-01-01"):
    panel = wf.load_panel()
    rows, curves = {}, {}

    for name in PROFILES:
        print(f"running {name} ...", flush=True)
        res, _ = wf.run(start=start, panel=panel, profile=name, verbose=False)
        m = compute_metrics(res["Model"])
        rows[name] = {
            "CAGR": m["CAGR"], "Volatility": m["Volatility"], "Sharpe": m["Sharpe"],
            "Max DD": m["Max Drawdown"], "Worst month": m["Worst Period"],
            "Avg BUYs": res["N_Picks"].mean(),
            "Avg cash": (1 - res["N_Picks"].clip(upper=10) / 10).mean(),
            "Pred. P(fall 10%)": res["Pick_Pred_Risk"].mean(),
            "Actual fall rate": res["Pick_Fall_Rate"].mean(),
        }
        curves[name] = res["Model"]

    for col in ["EqualWeight_Universe", "Nifty50"]:
        m = compute_metrics(res[col])
        rows[f"[{col}]"] = {"CAGR": m["CAGR"], "Volatility": m["Volatility"], "Sharpe": m["Sharpe"],
                            "Max DD": m["Max Drawdown"], "Worst month": m["Worst Period"]}

    table = pd.DataFrame(rows).T
    fmt = {"Sharpe": "{:.2f}", "Avg BUYs": "{:.1f}"}
    out = table.copy().astype(object)
    for c in table.columns:
        out[c] = [fmt.get(c, "{:.1%}").format(v) if pd.notna(v) else "" for v in table[c]]

    print(f"\nPROFILES {res.index[0].date()} -> {res['Exit'].iloc[-1].date()}, "
          f"monthly rebalance, 25 bps per side\n")
    print(out.to_string())
    wf.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(wf.OUT_DIR / "profiles.csv")
    pd.DataFrame(curves).to_csv(wf.OUT_DIR / "profiles_returns.csv")


if __name__ == "__main__":
    main()
