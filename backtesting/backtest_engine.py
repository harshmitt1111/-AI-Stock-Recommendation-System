import pandas as pd
import numpy as np

class BacktestEngine:

    def __init__(self, initial_capital=1000000):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.portfolio = {}
        self.equity_curve = []

    def rebalance_portfolio(self, recommendations, prices):

        self.portfolio = {}

        allocation = self.cash / len(recommendations)

        for stock in recommendations:

            price = prices.get(stock)

            if price is None:
                continue

            shares = allocation / price

            self.portfolio[stock] = shares

        self.cash = 0


    def update_portfolio_value(self, prices):

        value = self.cash

        for stock, shares in self.portfolio.items():

            if stock in prices:
                value += shares * prices[stock]

        self.equity_curve.append(value)

        return value