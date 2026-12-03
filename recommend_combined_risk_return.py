"""Join return and risk predictions for the same market date."""

from pathlib import Path

import pandas as pd

PRED_DIR = Path(__file__).resolve().parent / "data" / "predictions"


def main():
    return_files = {f.stem.split("_")[-1]: f for f in PRED_DIR.glob("return_predictions_*.csv")}
    risk_files = {f.stem.split("_")[-1]: f for f in PRED_DIR.glob("risk_predictions_*.csv")}

    common = sorted(set(return_files) & set(risk_files))
    if not common:
        raise FileNotFoundError(
            "Need return_predictions_<date>.csv and risk_predictions_<date>.csv for the same "
            "date. Run predict_next_month_returns.py and recommend_with_user_risk.py."
        )
    date = common[-1]
    newest = max(set(return_files) | set(risk_files))
    if date != newest:
        print(f"[WARN] Newest prediction file is {newest}, but only {date} has both "
              f"risk and return predictions; using {date}.")
    print(f"[INFO] Market date: {date}")

    df = pd.read_csv(return_files[date]).merge(
        pd.read_csv(risk_files[date])[["SYMBOL", "prob_downside", "Risk_Bucket"]],
        on="SYMBOL", how="inner",
    )
    df["Return_Rank_Pct"] = df["Expected_30D_Excess_%"].rank(pct=True)
    df = df.sort_values("Expected_30D_Excess_%", ascending=False)

    print(df[["SYMBOL", "Expected_30D_Excess_%", "Return_Rank_Pct", "prob_downside",
              "Risk_Bucket"]].head(15).round(3).to_string(index=False))

    out_path = PRED_DIR / "combined_risk_return_recommendations.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved {len(df)} rows to: {out_path}")


if __name__ == "__main__":
    main()
