"""Single entry point for the pipeline.

    python run.py all                          # download -> ... -> backtest
    python run.py all --no-download            # same, using existing prices
    python run.py predict --profile conservative
    python run.py backtest
    python run.py all --dry-run                # list the steps without running

Settings (paths, dates, default profile, backtest options): config.toml
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from core.config import cfg

ROOT = Path(__file__).resolve().parent

STAGES = {
    "download": [
        ("Download prices", ["download_multiple_stocks.py"]),
    ],
    "prepare": [
        ("Clean prices", ["clean_all_stocks.py"]),
        ("Build features", ["feature_engineering_all_stocks.py"]),
        ("Label 1-month returns", ["regressor/label_all_stocks_regression.py"]),
    ],
    "train": [
        ("Train return model", ["regressor/train_model_regressor.py"]),
        ("Train downside-risk model", ["train_risk_model.py"]),
    ],
    "predict": [
        ("Live features", ["prepare_live_features.py"]),
        ("Downside risk", ["recommend_with_user_risk.py"]),
        ("Expected returns", ["predict_next_month_returns.py"]),
        ("Combine risk and return", ["recommend_combined_risk_return.py"]),
        ("Buy / Hold / Avoid", ["recommend_action_labels.py", "--profile", "{profile}"]),
    ],
    "backtest": [
        ("Walk-forward backtest", ["run_full_backtest.py"]),
    ],
}
ORDER = ["download", "prepare", "train", "predict", "backtest"]


def steps_for(command, download=True):
    stages = ORDER if command == "all" else [command]
    if not download:
        stages = [s for s in stages if s != "download"]
    return [step for stage in stages for step in STAGES[stage]]


def run_steps(steps, profile, dry_run=False):
    for n, (name, args) in enumerate(steps, 1):
        args = [a.replace("{profile}", profile) for a in args]
        print(f"\n[{n}/{len(steps)}] {name}: python {' '.join(args)}", flush=True)
        if dry_run:
            continue
        started = time.time()
        result = subprocess.run([sys.executable, *args], cwd=ROOT)
        if result.returncode != 0:
            print(f"\nFAILED at step {n}: {name}")
            return result.returncode
        print(f"  done in {time.time() - started:.0f}s")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="AI stock recommendation pipeline")
    parser.add_argument("command", choices=["all", *ORDER])
    parser.add_argument("--profile", type=str.lower, default=cfg.recommend.profile,
                        choices=["conservative", "balanced", "aggressive"],
                        help=f"risk profile for recommendations (default: {cfg.recommend.profile})")
    parser.add_argument("--no-download", action="store_true",
                        help="skip downloading prices (with 'all')")
    parser.add_argument("--dry-run", action="store_true", help="list steps without running")
    args = parser.parse_args(argv)

    steps = steps_for(args.command, download=not args.no_download)
    code = run_steps(steps, args.profile, args.dry_run)
    if code == 0 and not args.dry_run:
        print("\nAll steps completed.")
    return code


if __name__ == "__main__":
    sys.exit(main())
