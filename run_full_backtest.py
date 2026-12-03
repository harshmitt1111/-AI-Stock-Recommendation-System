"""Run the walk-forward backtest (see backtesting/walk_forward.py).

The previous version bought one day's picks at 2026 prices and valued them
against prices back to 1999, which produced a meaningless 22,000% return.

Usage:
    python run_full_backtest.py [--start 2018-01-01] [--top-n 10] [--cost-bps 25]
"""

from backtesting.walk_forward import main

if __name__ == "__main__":
    main()
