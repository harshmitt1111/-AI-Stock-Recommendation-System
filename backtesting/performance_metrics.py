"""Performance statistics computed from a series of *period* returns.

Working from returns (not an equity curve) avoids the old bug where a
mis-built curve produced a 22,000% "total return".
"""

import numpy as np
import pandas as pd


def compute_metrics(returns, periods_per_year=12, risk_free_annual=0.0):
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return {}

    equity = (1 + r).cumprod()
    years = len(r) / periods_per_year
    rf = (1 + risk_free_annual) ** (1 / periods_per_year) - 1
    excess = r - rf

    vol = r.std() * np.sqrt(periods_per_year)
    sharpe = excess.mean() / r.std() * np.sqrt(periods_per_year) if r.std() > 0 else 0.0
    drawdown = equity / equity.cummax() - 1

    return {
        "Total Return": equity.iloc[-1] - 1,
        "CAGR": equity.iloc[-1] ** (1 / years) - 1,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Max Drawdown": drawdown.min(),
        "Best Period": r.max(),
        "Worst Period": r.min(),
        "Win Rate": (r > 0).mean(),
    }


def relative_metrics(strategy, benchmark, periods_per_year=12):
    """How the strategy did *versus* a benchmark over the same periods."""
    s, b = pd.Series(strategy), pd.Series(benchmark)
    active = (s - b).dropna()
    te = active.std() * np.sqrt(periods_per_year)
    return {
        "Excess Return (ann.)": active.mean() * periods_per_year,
        "Tracking Error": te,
        "Information Ratio": active.mean() * periods_per_year / te if te > 0 else 0.0,
        "Beat Benchmark %": (active > 0).mean(),
    }


def format_metrics(metrics):
    pct = {"Sharpe", "Information Ratio", "Mean IC", "IC t-stat"}
    return "\n".join(
        f"  {k:<22}{v:>10.2f}" if k in pct else f"  {k:<22}{v:>10.2%}"
        for k, v in metrics.items()
    )
