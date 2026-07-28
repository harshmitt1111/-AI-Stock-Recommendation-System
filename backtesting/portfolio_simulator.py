import pandas as pd


def simulate_portfolio(engine, predictions_df, price_data):

    predictions_df["date"] = pd.to_datetime(predictions_df["date"])

    start_date = predictions_df["date"].min()

    buy_stocks = predictions_df[
        predictions_df["action"] == "BUY"
    ]["symbol"].tolist()

    prices = {}

    # Buy at start date
    for stock in buy_stocks:

        if stock not in price_data:
            continue

        df = price_data[stock]
        df.index = pd.to_datetime(df.index)

        closest_idx = df.index.get_indexer([start_date], method="nearest")[0]
        closest_date = df.index[closest_idx]

        prices[stock] = df.loc[closest_date]["Close"]

    engine.rebalance_portfolio(buy_stocks, prices)

    # Now simulate portfolio value across future dates
    all_dates = sorted(price_data[buy_stocks[0]].index)

    for date in all_dates:

        daily_prices = {}

        for stock in buy_stocks:

            if stock not in price_data:
                continue

            df = price_data[stock]

            if date in df.index:
                daily_prices[stock] = df.loc[date]["Close"]

        engine.update_portfolio_value(daily_prices)

    return engine.equity_curve