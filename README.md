## AI Stock Recommendation System
## This project is still in the development phase and is meant for learning and research purposes. It is not intended for real investment decisions.
## Overview
This project builds a machine learning pipeline for Indian stock selection using historical market data, feature engineering, risk prediction, return prediction, recommendation generation, and backtesting.

## Pipeline
1. Download stock data
2. Clean data
3. Generate technical features
4. Train ML models
5. Predict downside risk
6. Predict expected returns
7. Combine risk and return scores
8. Generate Buy/Hold/Sell recommendations
9. Backtest the strategy

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
python run_full_ml_pipeline.py
```

## Tests
```bash
python -m pytest -q
```

## Backtest
```bash
python run_full_backtest.py --start 2018-01-01 --top-n 10 --cost-bps 25
```
Walk-forward: every month the model is retrained only on labels already known
at that date (21-day embargo), picks the top 10 stocks, holds them for a month
and pays 25 bps per side. Results are written to `data/backtests/walk_forward_*`.

Latest run (Jan 2018 - Feb 2026, net of costs):

| Strategy | CAGR | Sharpe | Max DD |
|---|---|---|---|
| Model (top 10) | 21.6% | 0.87 | -38% |
| 12-month momentum, top 10 (no ML) | 21.6% | 0.99 | -30% |
| Equal-weight, all stocks | 20.3% | 1.13 | -29% |
| Nifty 50 | 11.3% | 0.72 | -32% |

Mean rank IC is 0.01 (t = 0.8): the model does not yet rank stocks better
than chance, and does not beat simple baselines.

**Known limitations:** the universe is today's Nifty-100 list, so the
backtest has survivorship bias and all strategies look better than they
would have in real time.
