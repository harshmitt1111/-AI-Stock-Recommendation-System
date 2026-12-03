"""Label every stock BUY / HOLD / AVOID for a risk profile.

Rules (core/recommend.py):
  * BUY   - the 10 best-ranked stocks by predicted return among those whose
            P(10% fall within a month) is within the profile's tolerance
  * AVOID - bottom 30% by predicted return, or risk well over tolerance
  * HOLD  - everything else

Usage:
    python recommend_action_labels.py --profile balanced
"""

import argparse
from pathlib import Path

import pandas as pd

from core.config import cfg
from core.recommend import PROFILES, assign_actions, get_profile

PREDICTIONS_DIR = cfg.paths.predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default=cfg.recommend.profile, type=str.lower,
                        choices=list(PROFILES))
    args = parser.parse_args()
    profile, rules = get_profile(args.profile)

    df = pd.read_csv(PREDICTIONS_DIR / "combined_risk_return_recommendations.csv")
    df["Action"] = assign_actions(
        df["Expected_30D_Excess_%"], df["prob_downside"], profile
    ).values

    order = {"BUY": 0, "HOLD": 1, "AVOID": 2}
    df = df.sort_values(["Action", "Expected_30D_Excess_%"],
                        key=lambda c: c.map(order) if c.name == "Action" else -c)

    print(f"\nPROFILE: {profile}  (max P(10% fall within a month) = {rules['max_risk']:.0%})")
    print(df["Action"].value_counts().reindex(order).fillna(0).astype(int).to_string())
    cols = ["SYMBOL", "Expected_30D_Excess_%", "prob_downside", "Risk_Bucket", "Action"]
    print("\nBUY list:")
    print(df[df["Action"] == "BUY"][cols].round(3).to_string(index=False))
    print("\nNote: in backtests the stocks this model ranks highest fell 10% somewhat more "
          "often than prob_downside predicts (e.g. 21% vs 17% for aggressive).")

    output_path = PREDICTIONS_DIR / "final_recommendations_with_actions.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
