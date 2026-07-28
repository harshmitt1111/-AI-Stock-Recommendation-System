import pandas as pd
import joblib
from pathlib import Path
import glob

# ===============================
# PATHS
# ===============================
FEATURES_DIR = Path("data/features")
MODEL_PATH = Path("models/rf_regressor.pkl")
SCALER_PATH = Path("models/scaler_regressor.pkl")
OUTPUT_DIR = Path("data/predictions")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ===============================
# LOAD LATEST LIVE FEATURES FILE
# ===============================
live_files = sorted(
    glob.glob(str(FEATURES_DIR / "live_features_*.csv")),
    reverse=True
)

if not live_files:
    raise FileNotFoundError(" No live_features_*.csv found in data/features/")

LIVE_FEATURES_PATH = live_files[0]
print(f"[INFO] Using live features: {LIVE_FEATURES_PATH}")
df_live = pd.read_csv(LIVE_FEATURES_PATH, parse_dates=["DATE"])

# ===============================
# REQUIRED FEATURE COLUMNS
# ===============================
FEATURE_COLS = [
    "Volatility_30d",
    "Volatility_90d",
    "Momentum_6m",
    "Momentum_12m",
    "Trend"
]

missing = [c for c in FEATURE_COLS if c not in df_live.columns]
if missing:
    raise ValueError(f"❌ Missing feature columns: {missing}")

X = df_live[FEATURE_COLS]

# ===============================
# LOAD MODEL & SCALER
# ===============================
print(" Loading regression model & scaler...")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ===============================
# SCALE FEATURES
# ===============================
X_scaled = scaler.transform(X)

# ===============================
# PREDICT RETURNS
# ===============================
print("[RUNNING] Predicting next 30-day returns...")
df_live["Expected_30D_Return"] = model.predict(X_scaled)

# Convert to percentage
df_live["Expected_30D_Return_%"] = df_live["Expected_30D_Return"] * 100

# ===============================
# SORT & FORMAT OUTPUT
# ===============================
df_out = (
    df_live[["DATE", "SYMBOL", "Expected_30D_Return_%"]]
    .sort_values("Expected_30D_Return_%", ascending=False)
    .reset_index(drop=True)
)

# ===============================
# SAVE RESULTS
# ===============================
market_date = df_out["DATE"].iloc[0].strftime("%Y-%m-%d")
output_path = OUTPUT_DIR / f"return_predictions_{market_date}.csv"

df_out.to_csv(output_path, index=False)

# ===============================
# DISPLAY RESULTS
# ===============================
print("\n NEXT 30-DAY RETURN PREDICTIONS\n")
print(df_out.to_string(index=False))

print("[OK] Saved to:", output_path)