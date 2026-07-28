import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from datetime import datetime

# ================================
# CONFIG
# ================================
LIVE_FEATURES_DIR = Path("data/features")
OUTPUT_DIR = Path("data/predictions")
OUTPUT_DIR.mkdir(exist_ok=True)

USER_PROFILE = "aggressive"  # Conservative | Balanced | Aggressive

# ================================
# LOAD LATEST LIVE FEATURES
# ================================
live_files = sorted(LIVE_FEATURES_DIR.glob("live_features_*.csv"))
if not live_files:
    raise FileNotFoundError("No live features found")

latest_live = live_files[-1]
df = pd.read_csv(latest_live)

print(f"[INFO] Using live features file: {latest_live.name}")

# ================================
# CALIBRATED RISK SCORE
# ================================
# Normalize volatility
df["vol_norm"] = (df["Volatility_30d"] - df["Volatility_30d"].min()) / (
    df["Volatility_30d"].max() - df["Volatility_30d"].min()
)

# Use momentum to approximate downside probability
df["prob_downside"] = 1 - df["Momentum_6m"].clip(lower=0)

# Combined risk score
df["Risk_Score"] = 0.6 * df["vol_norm"] + 0.4 * df["prob_downside"]

# ================================
# PERCENTILE-BASED RISK BUCKETS
# ================================
df["Risk_Percentile"] = rankdata(df["Risk_Score"], method="average") / len(df)

def risk_bucket(p):
    if p <= 0.40:
        return "Low"
    elif p <= 0.70:
        return "Medium"
    else:
        return "High"

df["Risk_Bucket"] = df["Risk_Percentile"].apply(risk_bucket)

# ================================
# USER PROFILE FILTERING
# ================================
if USER_PROFILE == "Conservative":
    df = df[df["Risk_Bucket"] == "Low"]

elif USER_PROFILE == "Balanced":
    df = df[df["Risk_Bucket"].isin(["Low", "Medium"])]

# Aggressive → no filtering

# ================================
# FINAL OUTPUT
# ================================
df_out = df[[
    "SYMBOL",
    "Risk_Bucket",
    "Risk_Score",
    "prob_downside"
]].sort_values("Risk_Score")

print("\nUSER RISK PROFILE:", USER_PROFILE)
print(df_out)

# ================================
# SAVE
# ================================
date_str = datetime.today().strftime("%Y-%m-%d")
output_path = OUTPUT_DIR / f"risk_predictions_{date_str}.csv"
df_out.to_csv(output_path, index=False)

print(f"\n Saved risk predictions to: {output_path}")
