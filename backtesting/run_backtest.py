import pandas as pd

from backtesting.backtest_engine import BacktestEngine
from backtesting.portfolio_simulator import simulate_portfolio
from backtesting.performance_metrics import compute_metrics

predictions = pd.read_csv("data/predictions/predictions.csv")

price_data = {}

symbols = predictions["symbol"].unique()

for s in symbols:
    price_data[s] = pd.read_csv(f"data/cleaned/{s}.csv", index_col="Date", parse_dates=True)

engine = BacktestEngine(initial_capital=1000000)

equity_curve = simulate_portfolio(engine, predictions, price_data)

metrics = compute_metrics(equity_curve)

print(metrics)