import os
import pandas as pd

from backtesting.backtest_engine import BacktestEngine
from backtesting.portfolio_simulator import simulate_portfolio
from backtesting.performance_metrics import compute_metrics


# -------------------------------
# PATHS
# -------------------------------

PREDICTIONS_PATH = "data/predictions/final_recommendations_with_actions.csv"
CLEANED_DATA_DIR = "data/cleaned"
BACKTEST_OUTPUT_DIR = "data/backtests"


# -------------------------------
# CREATE OUTPUT FOLDER
# -------------------------------

os.makedirs(BACKTEST_OUTPUT_DIR, exist_ok=True)


# -------------------------------
# LOAD PREDICTIONS
# -------------------------------

if not os.path.exists(PREDICTIONS_PATH):
    raise FileNotFoundError(
        f"Predictions file not found at {PREDICTIONS_PATH}"
    )

print("Loading predictions...")

predictions = pd.read_csv(PREDICTIONS_PATH)


# -------------------------------
# FIX COLUMN NAMES
# -------------------------------

predictions = predictions.rename(columns={
    "SYMBOL": "symbol",
    "Action": "action"
})


# -------------------------------
# ADD DATE COLUMN IF MISSING
# -------------------------------

if "date" not in predictions.columns:
    predictions["date"] = "2026-02-12"


# -------------------------------
# LOAD PRICE DATA
# -------------------------------

print("Loading price data...")

price_data = {}

# load all cleaned price files first
all_price_files = os.listdir(CLEANED_DATA_DIR)

for file in all_price_files:

    if not file.endswith(".csv"):
        continue

    symbol = file.replace(".NS.csv", "").replace(".csv", "")

    file_path = os.path.join(CLEANED_DATA_DIR, file)

    df = pd.read_csv(file_path)

# ensure date column is datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)

# ensure index is datetime
    df.index = pd.to_datetime(df.index)
    price_data[symbol] = df

print(f"Loaded price data for {len(price_data)} stocks")
# -------------------------------
# RUN BACKTEST
# -------------------------------

print("Running backtest...")

engine = BacktestEngine(initial_capital=1_000_000)

equity_curve = simulate_portfolio(
    engine,
    predictions,
    price_data
)


# -------------------------------
# SAVE EQUITY CURVE
# -------------------------------

equity_df = pd.DataFrame({
    "portfolio_value": equity_curve
})

equity_df.to_csv(
    os.path.join(BACKTEST_OUTPUT_DIR, "equity_curve.csv"),
    index=False
)


# -------------------------------
# COMPUTE METRICS
# -------------------------------

metrics = compute_metrics(equity_curve)

metrics_path = os.path.join(
    BACKTEST_OUTPUT_DIR,
    "performance_metrics.txt"
)

with open(metrics_path, "w") as f:
    for k, v in metrics.items():
        f.write(f"{k}: {v}\n")


# -------------------------------
# PRINT RESULTS
# -------------------------------

print("\nBacktest Completed\n")

print("Performance Metrics:")

for k, v in metrics.items():
    print(f"{k}: {v}")

print("\nSaved Results To:")
print("data/backtests/equity_curve.csv")
print("data/backtests/performance_metrics.txt")