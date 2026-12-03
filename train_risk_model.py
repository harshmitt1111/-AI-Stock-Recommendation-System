"""Train the live downside-risk model (definition in core/risk.py).

Fits the chosen variant on every row whose 21-day outcome is already known
and saves models/risk_model.joblib. Model selection and out-of-sample
results: python -m backtesting.compare_risk_models
"""

from backtesting.compare_risk_models import load_risk_panel
from core.risk import (
    RISK_MODEL_FEATURES,
    RISK_MODEL_KIND,
    RISK_MODEL_PATH,
    make_risk_model,
    save_risk_bundle,
)


def main():
    df, _ = load_risk_panel()
    y = df["Downside_Event"]
    model = make_risk_model(RISK_MODEL_KIND).fit(df[RISK_MODEL_FEATURES], y)
    save_risk_bundle(model, RISK_MODEL_KIND, RISK_MODEL_FEATURES,
                     train_end=df["Date"].max().date(), base_rate=y.mean())

    print(f"Trained '{RISK_MODEL_KIND}' on {len(df):,} rows "
          f"through {df['Date'].max().date()} (base rate {y.mean():.1%})")
    for vol in [0.15, 0.25, 0.35, 0.50]:
        x = df[RISK_MODEL_FEATURES].iloc[:1].copy()
        x["Volatility_30d"] = vol
        p = model.predict_proba(x)[:, 1][0]
        print(f"  30d volatility {vol:.0%} -> P(10% fall within a month) = {p:.1%}")
    print(f"Saved: {RISK_MODEL_PATH}")


if __name__ == "__main__":
    main()
