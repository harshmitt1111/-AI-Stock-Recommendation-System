import numpy as np

def compute_metrics(equity_curve):

    if len(equity_curve) < 2:
        return {
            "Total Return": 0,
            "Sharpe Ratio": 0,
            "Max Drawdown": 0
        }

    equity_curve = np.array(equity_curve)

    if equity_curve[0] == 0:
        equity_curve[0] = 1

    returns = np.diff(equity_curve) / equity_curve[:-1]

    total_return = (equity_curve[-1] / equity_curve[0]) - 1

    if np.std(returns) == 0:
        sharpe = 0
    else:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)

    cumulative_max = np.maximum.accumulate(equity_curve)

    drawdown = (equity_curve - cumulative_max) / cumulative_max

    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown
    }