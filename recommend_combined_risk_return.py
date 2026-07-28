import pandas as pd
from pathlib import Path

# =========================
# PATHS
# =========================
BASE_DIR = Path(__file__).resolve().parent
PRED_DIR = BASE_DIR / "data" / "predictions"

# =========================
# FIND LATEST FILES
# =========================
risk_files = sorted(PRED_DIR.glob("risk_predictions_*.csv"))
return_files = sorted(PRED_DIR.glob("return_predictions_*.csv"))

print("[INFO] Looking for prediction files...")
print("Risk files found   :", [f.name for f in risk_files])
print("Return files found :", [f.name for f in return_files])

if not risk_files:
    raise FileNotFoundError(
        " No risk_predictions_*.csv found.\n"
        " Run: python recommend_with_user_risk.py"
    )

if not return_files:
    raise FileNotFoundError(
        " No return_predictions_*.csv found.\n"
        " Run: python predict_next_month_returns.py"
    )

latest_risk = risk_files[-1]
latest_return = return_files[-1]

print("[INFO] Using risk file :", latest_risk.name)
print("[INFO] Using return file :", latest_return.name)

# =========================
# LOAD DATA
# =========================
df_risk = pd.read_csv(latest_risk)
df_return = pd.read_csv(latest_return)

# =========================
# MERGE RISK + RETURN
# =========================
df = df_return.merge(
    df_risk[["SYMBOL", "prob_downside", "Risk_Bucket"]],
    on="SYMBOL",
    how="inner"
)

# =========================
# RISK-ADJUSTED SCORE
# =========================
df["Risk_Adjusted_Score"] = (
    df["Expected_30D_Return_%"] * (1 - df["prob_downside"])
)

df = df.sort_values("Risk_Adjusted_Score", ascending=False)

# =========================
# OUTPUT
# =========================
print("[RUNNING] Combined Risk + Return Recommendations")
print(df[[
    "SYMBOL",
    "Expected_30D_Return_%",
    "prob_downside",
    "Risk_Bucket",
    "Risk_Adjusted_Score"
]])

out_path = PRED_DIR / "combined_risk_return_recommendations.csv"
df.to_csv(out_path, index=False)

print("[OK] Saved combined recommendations to:", out_path)
