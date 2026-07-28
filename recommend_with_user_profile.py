import pandas as pd
from pathlib import Path

USER_PROFILE = "Aggressive"  # Change here

INPUT_FILE = Path("data/predictions/action_recommendations.csv")
OUTPUT_FILE = Path(f"data/predictions/user_recommendations_{USER_PROFILE.lower()}.csv")

print(f"\n👤 USER RISK PROFILE: {USER_PROFILE}")

df = pd.read_csv(INPUT_FILE)

df["score_pct"] = df["Risk_Adjusted_Score"].rank(pct=True)

profile_rules = {
    "Conservative": (0.80, 0.40),
    "Balanced": (0.70, 0.30),
    "Aggressive": (0.60, 0.20)
}

buy_cutoff, avoid_cutoff = profile_rules[USER_PROFILE]

def user_action(p):
    if p >= buy_cutoff:
        return "BUY"
    elif p <= avoid_cutoff:
        return "AVOID"
    else:
        return "HOLD"

df["User_Action"] = df["score_pct"].apply(user_action)

df = df.drop(columns=["score_pct"])

print("\n🎯 USER-SPECIFIC RECOMMENDATIONS")
print(df[["SYMBOL", "Expected_30D_Return_%", "prob_downside", "User_Action"]])

df.to_csv(OUTPUT_FILE, index=False)
print(f"\n💾 Saved to: {OUTPUT_FILE}")
