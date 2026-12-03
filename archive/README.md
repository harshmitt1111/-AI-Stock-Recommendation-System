# Archive

Earlier experiments that are **not part of the pipeline** (`python run.py all`).
Kept for reference; they are not maintained or tested.

| File | What it was | Why it is archived |
|---|---|---|
| `regime/` | Transformer classifying the Nifty market regime (Bear/Sideways/Bull) | The label was `MA50 > MA200`, which is also an input, so the model only learns a comparison; the sequence length was 1, so attention did nothing; the train/test split was shuffled; `predict_market_regime.py` read the wrong file; and the prediction was never used downstream. Needs `torch` (no longer in `requirements.txt`). |
| `calibrate_risk_one_stock.py`, `calibrate_risk_all_stocks.py`, `define_risk_buckets.py` | Volatility/drawdown risk buckets from 1999-2015 | Superseded by the downside-risk model in `core/risk.py`. |
| `recommend_top_stocks.py` | Top-3 picks per date from the 12-month classifier | Demo only; trained without an embargo. Superseded by `recommend_action_labels.py`. |
| `download_nse_bhavcopy.py` | Daily NSE bhavcopy download | Uses the pre-2024 archive URL NSE retired, was missing `import os`, and only fetched 3 hard-coded stocks. |
| `run_daily_pipeline.py` | Daily runner | Used `os.system` and ignored failures. Replaced by `run.py`. |

These scripts use paths relative to the repo root, so run them from there
(e.g. `python archive/regime/prepare_regime_data.py`).
