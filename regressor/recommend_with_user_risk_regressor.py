import pandas as pd
import joblib
from pathlib import Path

FEATURES_DIR = Path("data/features")
MODEL_PATH = Path("models/rf_regressor.pkl")
SCALER_PATH = Path("models/scaler_regressor.pkl")

FEATURE_COLS = [
    "Volatility_30d",
    "Volatility_90d",
    "Momentum_6m",
    "Momentum_12m",
    "Trend"
]

USER_RISK_PROFILE = "Aggressive"  # Conservative | Moderate | Aggressive

# Load latest live features
live_files = sorted(FEATURES_DIR.glob("live_features_*.csv"))
if not live_files:
    raise FileNotFoundError("❌ No live features found")

live_file = live_files[-1]
print(f"✅ Using live features: {live_file.name}")

df_live = pd.read_csv(live_file, parse_dates=["DATE"])
df_live.set_index("DATE", inplace=True)

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

X_live = scaler.transform(df_live[FEATURE_COLS])
df_live["Predicted_1M_Return"] = model.predict(X_live)

# Risk-based filtering
if USER_RISK_PROFILE == "Conservative":
    recs = df_live[
        (df_live["Predicted_1M_Return"] > 0.01) &
        (df_live["Volatility_30d"] < 0.02)
    ]
elif USER_RISK_PROFILE == "Moderate":
    recs = df_live[df_live["Predicted_1M_Return"] > 0.02]
else:  # Aggressive
    recs = df_live.sort_values(
        "Predicted_1M_Return", ascending=False
    )

print(f"\n📈 RECOMMENDATIONS ({USER_RISK_PROFILE})\n")
print(
    recs[["SYMBOL", "Predicted_1M_Return"]]
    .sort_values("Predicted_1M_Return", ascending=False)
    .round(4)
)
