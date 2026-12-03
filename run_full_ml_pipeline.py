import subprocess
import sys


def run_step(step_name, command):

    print("\n===================================================")
    print("RUNNING STEP:", step_name)
    print("COMMAND:", command)
    print("===================================================\n")

    result = subprocess.run(
        [sys.executable, command],
        text=True
    )

    if result.returncode != 0:
        print("\nFAILED STEP:", step_name)
        sys.exit(1)

    print("\nSTEP COMPLETED:", step_name)


def main():

    print("\n===================================================")
    print("EQUIBRIAN - FULL AI PIPELINE STARTED")
    print("===================================================\n")


    # -----------------------------
    # DATA INGESTION LAYER
    # -----------------------------

    run_step(
        "Download Stock Data",
        "download_multiple_stocks.py"
    )

    run_step(
        "Clean Stock Data",
        "clean_all_stocks.py"
    )

    run_step(
        "Feature Engineering",
        "feature_engineering_all_stocks.py"
    )


    # -----------------------------
    # RETURN MODEL TRAINING
    # -----------------------------

    run_step(
        "Label 1-Month Returns",
        "regressor/label_all_stocks_regression.py"
    )

    run_step(
        "Train Return Model",
        "regressor/train_model_regressor.py"
    )

    run_step(
        "Train Downside-Risk Model",
        "train_risk_model.py"
    )


    # -----------------------------
    # MARKET REGIME MODEL
    # -----------------------------

    run_step(
        "Prepare Regime Dataset",
        "regime/prepare_regime_data.py"
    )

    run_step(
        "Train Regime Transformer",
        "regime/train_regime_transformer.py"
    )

    run_step(
        "Predict Market Regime",
        "regime/predict_market_regime.py"
    )


    # -----------------------------
    # STOCK PREDICTION SYSTEM
    # -----------------------------

    run_step(
        "Prepare Live Features",
        "prepare_live_features.py"
    )

    run_step(
        "Risk Prediction",
        "recommend_with_user_risk.py"
    )

    run_step(
        "Return Prediction (30-Day)",
        "predict_next_month_returns.py"
    )

    run_step(
        "Combined Risk + Return Recommendation",
        "recommend_combined_risk_return.py"
    )

    run_step(
        "Final Action Labels",
        "recommend_action_labels.py"
    )


    # -----------------------------
    # BACKTESTING ENGINE
    # -----------------------------

    run_step(
        "Run Backtesting Engine",
        "run_full_backtest.py"
    )


    print("\n===================================================")
    print("PIPELINE EXECUTED SUCCESSFULLY")
    print("FINAL OUTPUTS READY")
    print("===================================================\n")


if __name__ == "__main__":
    main()