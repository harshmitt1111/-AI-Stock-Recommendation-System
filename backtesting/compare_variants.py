"""Compare model variants with a development / hold-out split.

Protocol (fixed before looking at any results):
  * Variants are listed in VARIANTS below; nothing is added after the fact.
  * All variants are compared on the DEVELOPMENT period only.
  * The winner is the variant with the highest mean rank IC on development
    (IC measures ranking skill, which is what stock selection needs, and is
    less noisy than portfolio return).
  * Only the winner, plus the baseline for reference, is run once on the
    HOLD-OUT period, with `--holdout`.

Usage:
    python -m backtesting.compare_variants            # development comparison
    python -m backtesting.compare_variants --holdout extended_rank_xs
"""

import argparse

import numpy as np
import pandas as pd

from backtesting import walk_forward as wf
from backtesting.performance_metrics import compute_metrics
from core.features import EXTENDED_FEATURE_COLS, LEGACY_FEATURE_COLS

DEV = ("2018-01-01", "2023-12-31")
HOLDOUT = ("2024-01-01", None)

VARIANTS = {
    "baseline":            dict(features=LEGACY_FEATURE_COLS,   target="raw",    xs_rank=False),
    "legacy_excess":       dict(features=LEGACY_FEATURE_COLS,   target="excess", xs_rank=False),
    "legacy_rank_xs":      dict(features=LEGACY_FEATURE_COLS,   target="rank",   xs_rank=True),
    "extended_excess":     dict(features=EXTENDED_FEATURE_COLS, target="excess", xs_rank=False),
    "extended_excess_xs":  dict(features=EXTENDED_FEATURE_COLS, target="excess", xs_rank=True),
    "extended_rank_xs":    dict(features=EXTENDED_FEATURE_COLS, target="rank",   xs_rank=True),
}


def summarise(name, res):
    m = compute_metrics(res["Model"])
    ew = compute_metrics(res["EqualWeight_Universe"])
    ic = res["IC"].dropna()
    return {
        "Variant": name,
        "Mean IC": ic.mean(),
        "IC t-stat": ic.mean() / ic.std() * np.sqrt(len(ic)),
        "IC>0 %": (ic > 0).mean(),
        "CAGR": m["CAGR"],
        "Sharpe": m["Sharpe"],
        "Max DD": m["Max Drawdown"],
        "vs EW CAGR": m["CAGR"] - ew["CAGR"],
        "Turnover": res["Turnover"].mean(),
    }


def run_period(names, start, end, panel):
    rows, refs = [], None
    for name in names:
        print(f"  running {name} ...", flush=True)
        res, _ = wf.run(start=start, end=end, panel=panel, verbose=False, **VARIANTS[name])
        rows.append(summarise(name, res))
        refs = res
    # Non-ML references from the last run (identical across variants)
    for col in ["Momentum_12m", "EqualWeight_Universe"]:
        m = compute_metrics(refs[col])
        rows.append({"Variant": f"[{col}]", "CAGR": m["CAGR"], "Sharpe": m["Sharpe"],
                     "Max DD": m["Max Drawdown"]})
    return pd.DataFrame(rows).set_index("Variant")


def show(table, title):
    fmt = {"Mean IC": "{:.3f}", "IC t-stat": "{:.2f}", "IC>0 %": "{:.0%}", "CAGR": "{:.1%}",
           "Sharpe": "{:.2f}", "Max DD": "{:.0%}", "vs EW CAGR": "{:+.1%}", "Turnover": "{:.0%}"}
    out = table.copy().astype(object)
    for c, f in fmt.items():
        out[c] = [f.format(v) if pd.notna(v) else "" for v in table[c]]
    print(f"\n{title}\n{out.to_string()}\n")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", metavar="VARIANT",
                        help="run this variant (and the baseline) on the hold-out period")
    args = parser.parse_args()

    print("Loading price panel...")
    panel = wf.load_panel()

    if args.holdout:
        names = ["baseline", args.holdout] if args.holdout != "baseline" else ["baseline"]
        table = run_period(names, *HOLDOUT, panel)
        out = show(table, f"HOLD-OUT {HOLDOUT[0]} -> end (run once)")
        out.to_csv(wf.OUT_DIR / "variants_holdout.csv")
        return

    table = run_period(list(VARIANTS), *DEV, panel)
    out = show(table, f"DEVELOPMENT {DEV[0]} -> {DEV[1]}")
    out.to_csv(wf.OUT_DIR / "variants_dev.csv")
    winner = table.drop(index=[i for i in table.index if i.startswith("[")])["Mean IC"].idxmax()
    print(f"Selected by rule (highest dev mean IC): {winner}")


if __name__ == "__main__":
    main()
