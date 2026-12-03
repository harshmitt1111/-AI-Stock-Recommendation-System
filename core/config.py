"""Pipeline settings, loaded once from config.toml at the repo root.

    from core.config import cfg
    cfg.paths.cleaned        # absolute Path
    cfg.backtest.top_n       # 10

Missing keys fall back to DEFAULTS, so an empty or absent config.toml works.
Set STOCKAI_CONFIG=/path/to/other.toml to use a different file.
"""

import copy
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "paths": {
        "universe": "data/universe/nifty_100_plus.csv",
        "raw": "data/raw",
        "cleaned": "data/cleaned",
        "features": "data/features",
        "predictions": "data/predictions",
        "backtests": "data/backtests",
        "benchmark": "data/benchmark/NIFTY50.csv",
        "models": "models",
    },
    "data": {
        "download_start": "2015-01-01",
        "feature_start": "2015-01-01",
        "benchmark_symbol": "^NSEI",
    },
    "recommend": {"profile": "balanced"},
    "backtest": {"start": "2018-01-01", "top_n": 10, "cost_bps": 25, "retrain_months": 6},
}


def load_config(path=None):
    path = Path(path or os.environ.get("STOCKAI_CONFIG") or ROOT / "config.toml")
    merged = copy.deepcopy(DEFAULTS)

    if path.exists():
        with open(path, "rb") as f:
            user = tomllib.load(f)
        for section, values in user.items():
            if section not in merged:
                raise ValueError(f"{path}: unknown section [{section}]")
            unknown = set(values) - set(merged[section])
            if unknown:
                raise ValueError(f"{path}: unknown keys in [{section}]: {sorted(unknown)}")
            merged[section].update(values)

    base = path.parent if path.exists() else ROOT
    merged["paths"] = {k: (base / v).resolve() for k, v in merged["paths"].items()}
    return SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in merged.items()})


cfg = load_config()
