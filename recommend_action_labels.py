import pandas as pd
from pathlib import Path

# ================================
# CONFIG
# ================================
USER_PROFILE = "Balanced"  # Conservative | Balanced | Aggressive
PREDICTIONS_DIR = Path("data/predictions")

# ================================
# LOAD COMBINED FILE
# ================================
combined_file = PREDICTIONS_DIR / "combined_risk_return_recommendations.csv"
df = pd.read_csv(combined_file)

print("\nFINAL STOCK RECOMMENDATIONS")
print("User Profile:", USER_PROFILE)

# ================================
# ACTION LOGIC
# ================================
def decide_action(row):
    ret = row["Expected_30D_Return_%"]
    risk = row["Risk_Bucket"]

    if USER_PROFILE == "Conservative":
        if risk == "Low" and ret >= 4:
            return "BUY"
        elif risk == "Low":
            return "HOLD"
        else:
            return "AVOID"

    if USER_PROFILE == "Balanced":
        if risk in ["Low", "Medium"] and ret >= 5:
            return "BUY"
        elif risk == "High" and ret >= 7:
            return "HOLD"
        elif ret >= 3:
            return "HOLD"
        else:
            return "AVOID"

    if USER_PROFILE == "Aggressive":
        if ret >= 4:
            return "BUY"
        elif ret >= 1:
            return "HOLD"
        else:
            return "AVOID"

df["Action"] = df.apply(decide_action, axis=1)

# ================================
# SORT & DISPLAY
# ================================
df = df.sort_values(
    by=["Action", "Expected_30D_Return_%"],
    ascending=[True, False]
)

print(df[["SYMBOL", "Expected_30D_Return_%", "Risk_Bucket", "Action"]])

# ================================
# SAVE
# ================================
output_path = PREDICTIONS_DIR / "final_recommendations_with_actions.csv"
df.to_csv(output_path, index=False)

print(f"\nSaved to: {output_path}")
