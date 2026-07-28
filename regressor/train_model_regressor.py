import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

DATA_PATH = Path("data/features/all_stock_labeled_regression.csv")

FEATURE_COLS = [
    "Volatility_30d",
    "Volatility_90d",
    "Momentum_6m",
    "Momentum_12m",
    "Trend"
]

TARGET_COL = "Target_1M_Return"

TRAIN_END_DATE = "2021-12-31"
TEST_START_DATE = "2022-01-01"

print("🔹 Loading regression dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["DATE"])
df = df.sort_values("DATE")

train_df = df[df["DATE"] <= TRAIN_END_DATE]
test_df = df[df["DATE"] >= TEST_START_DATE]

X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET_COL]

X_test = test_df[FEATURE_COLS]
y_test = test_df[TARGET_COL]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(
    n_estimators=400,
    max_depth=8,
    min_samples_leaf=20,
    random_state=42,
    n_jobs=-1
)

print("🚀 Training Random Forest Regressor...")
model.fit(X_train_scaled, y_train)

preds = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print("\n📊 REGRESSION PERFORMANCE")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/rf_regressor.pkl")
joblib.dump(scaler, "models/scaler_regressor.pkl")

print("\n✅ Regressor model & scaler saved")
print("📁 models/rf_regressor.pkl")
print("📁 models/scaler_regressor.pkl")
