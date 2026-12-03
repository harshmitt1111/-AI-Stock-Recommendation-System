# AI Stock Recommendation System

> **For learning and research only.** This is not investment advice and is not
> intended for real investment decisions.

A machine-learning pipeline for Indian large-cap stocks (a Nifty-100 universe).
It downloads daily prices, builds features, predicts each stock's next-month
return relative to its peers and its chance of a 10% fall, turns these into
Buy / Hold / Avoid for a chosen risk profile, and checks everything with a
walk-forward backtest.

## Quickstart
Requires Python 3.11+.

```bash
pip install -r requirements.txt
python run.py all                      # download -> prepare -> train -> predict -> backtest
```

Generated data and models are not stored in git; the first `run.py all`
downloads prices from Yahoo Finance (about 1-2 minutes) and builds the rest
(about 1 minute).

## Commands
| Command | What it does |
|---|---|
| `python run.py download` | Prices for every stock in the universe, plus the Nifty 50 benchmark |
| `python run.py prepare` | Clean prices, build features, label next-month returns |
| `python run.py train` | Train the return model and the downside-risk model |
| `python run.py predict --profile balanced` | Live predictions and Buy / Hold / Avoid (`conservative`, `balanced`, `aggressive`) |
| `python run.py backtest` | Walk-forward backtest, results in `data/backtests/` |
| `python run.py all --no-download` | Everything except the download |
| `python -m pytest -q` | Tests (use synthetic data, no download needed) |

Add `--dry-run` to any command to list its steps without running them.

## Configuration
All paths, dates and defaults are in [`config.toml`](config.toml): data
folders, download start date, default risk profile, and backtest settings
(start date, number of stocks, transaction cost). Unknown keys are rejected,
so a typo fails loudly. To use another file: `STOCKAI_CONFIG=my.toml python run.py all`.

The stock universe is `data/universe/nifty_100_plus.csv`, one Yahoo ticker per row.

## Project layout
```
run.py                     single entry point
config.toml                settings
core/                      shared code used by both training and live use
  prices.py                read/write price files (handles every yfinance format)
  features.py              the one definition of every feature
  model.py                 return model: settings, saving, live prediction
  risk.py                  downside-risk model: P(10% fall within a month)
  recommend.py             Buy / Hold / Avoid rules per risk profile
  config.py                loads config.toml
backtesting/               walk-forward backtest and model-selection scripts
regressor/                 return labels and return-model training
*.py (root)                pipeline steps called by run.py
tests/                     pytest suite
archive/                   earlier experiments not used by the pipeline (see its README)
data/                      generated, not in git (except data/universe/)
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
