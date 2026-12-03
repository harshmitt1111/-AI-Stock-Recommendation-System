import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

import pandas as pd

from core.config import cfg
from core.model import load_bundle, predict_live

FEATURES_DIR = cfg.paths.features
# Annualised 30-day volatility cap for Conservative. Was 0.02 when live
# volatility was (wrongly) a daily figure; 0.02 * sqrt(252) keeps the intent.
CONSERVATIVE_MAX_VOL = 0.32

USER_RISK_PROFILE = "Aggressive"  # Conservative | Moderate | Aggressive

# Load latest live features
live_files = sorted(FEATURES_DIR.glob("live_features_*.csv"))
if not live_files:
    raise FileNotFoundError("❌ No live features found")

live_file = live_files[-1]
print(f"✅ Using live features: {live_file.name}")

df_live = pd.read_csv(live_file, parse_dates=["DATE"])
df_live.set_index("DATE", inplace=True)

df_live = predict_live(df_live, load_bundle())
df_live["Predicted_1M_Return"] = df_live["Expected_Return"]

# Risk-based filtering
if USER_RISK_PROFILE == "Conservative":
    recs = df_live[
        (df_live["Predicted_1M_Return"] > 0.01) &
        (df_live["Volatility_30d"] < CONSERVATIVE_MAX_VOL)
    ]
elif USER_RISK_PROFILE == "Moderate":
    recs = df_live[df_live["Predicted_1M_Return"] > 0.02]
else:  # Aggressive
    recs = df_live.sort_values(
        "Predicted_1M_Return", ascending=False
    )

print(f"\n📈 RECOMMENDATIONS ({USER_RISK_PROFILE})\n")
print(
    recs[["SYMBOL", "Predicted_1M_Return"]]
    .sort_values("Predicted_1M_Return", ascending=False)
    .round(4)
)
