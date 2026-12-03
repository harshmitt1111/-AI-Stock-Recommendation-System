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

### Model
`core/model.py`: a random forest that predicts each stock's next-month return
**relative to the universe average**, from 11 features (`core/features.py`)
**ranked across stocks on each date**. Training and live prediction share the
same feature and model code; the saved model refuses to run if the feature
list changes.

### How it was chosen
`python -m backtesting.compare_variants` compares six variants fixed in
advance, on 2018-2023 only, and picks the one with the highest mean rank IC.
2024-2026 was held out and evaluated once.

| Development 2018-2023 | Mean IC | IC t-stat | CAGR | Sharpe |
|---|---|---|---|---|
| Previous model (raw return, 5 features) | 0.025 | 1.5 | 26.3% | 0.96 |
| **Chosen: excess return, 11 ranked features** | **0.061** | **3.3** | 40.1% | 1.41 |
| 12-month momentum (no ML) | - | - | 29.2% | 1.22 |
| Equal-weight universe | - | - | 23.1% | 1.17 |

| Hold-out 2024 - Feb 2026 | Mean IC | CAGR | Sharpe |
|---|---|---|---|
| Previous model | -0.019 | 9.0% | 0.54 |
| **Chosen model** | -0.004 | 17.2% | 0.91 |
| 12-month momentum (no ML) | - | 2.0% | 0.20 |
| Equal-weight universe | - | 12.7% | 1.02 |

**The ranking edge did not hold up on the hold-out period** (IC about 0). The
new model is better than the previous one in both periods, but there is no
evidence yet that it predicts returns better than chance going forward.

### Downside risk and recommendations
`prob_downside` is the model probability that a stock falls **10% or more below
today's close at some point in the next month** (`core/risk.py`). A logistic
regression on 30-day volatility beat richer models on 2022-2023 validation and
beat the base rate on the 2024-2026 hold-out (AUC 0.61), with observed fall
rates rising from 5.5% to 24% across its risk bands.

```bash
python recommend_action_labels.py --profile conservative|balanced|aggressive
```
Each profile **BUYs the 10 best-ranked stocks whose prob_downside is within its
tolerance** (conservative 10%, balanced 13%, aggressive no limit); unfilled
slots are cash. AVOID = bottom 30% by predicted return, or risk well over
tolerance. Backtest 2018 - Feb 2026 (`python -m backtesting.compare_profiles`):

| Profile | CAGR | Volatility | Max DD | Avg cash |
|---|---|---|---|---|
| Conservative | -0.6% | 11.4% | -23% | 42% |
| Balanced | 17.9% | 18.5% | -28% | 3% |
| Aggressive | 33.8% | 25.2% | -34% | 0% |
| Equal-weight universe | 20.3% | 18.0% | -29% | - |

Risk is ordered as intended. **Conservative is a capital-protection setting by
design:** it only buys stocks with under a 10% estimated chance of a 10% fall,
and holds cash when fewer than 10 qualify (on average ~6 do, so ~42% cash).
Over 2018-2026 that protected against losses but earned no return, as
low-volatility stocks lagged. The stocks the return model ranks highest also fell 10%
more often than prob_downside predicted (21% vs 17% for aggressive).

**Known limitations:**
- The universe is today's Nifty-100 list, so the
backtest has survivorship bias and all strategies look better than they
would have in real time.
- Predictions lean towards high-volatility stocks, whose large swings dominate
the excess-return target. Buy/Hold/Avoid thresholds and the downside-risk
score have not been recalibrated yet.
