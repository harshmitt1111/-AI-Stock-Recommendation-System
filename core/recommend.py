"""Buy / Hold / Avoid rules, shared by the live recommender and the backtest.

The return model is useful for *ranking* stocks but not for predicting how
much they will move, so actions use each stock's rank on predicted return,
combined with the profile's tolerance for the chance of a 10% fall within a
month (core.risk).

Thresholds were fixed before backtesting them; the backtest checks that the
profiles behave as described (lower risk for conservative), not which
thresholds score best. See backtesting/compare_profiles.py.
"""

import pandas as pd

PROFILES = {
    # max_risk: highest acceptable P(10% fall within a month)
    # Capital protection by design: often partly in cash, since only ~6
    # stocks typically qualify (backtest 2018-2026: -0.6% CAGR, 11% vol).
    "conservative": {"max_risk": 0.10},
    "balanced": {"max_risk": 0.13},   # roughly the long-run average
    "aggressive": {"max_risk": 1.00},  # no risk filter
}

PORTFOLIO_SIZE = 10       # every profile holds 10 stocks (1/10 each); the
                          # profile changes WHICH stocks, not how concentrated
AVOID_PERCENTILE = 0.30   # bottom 30% by predicted return (whole universe)
RISK_MARGIN = 0.05        # this far over tolerance -> AVOID regardless of return


def get_profile(name):
    key = str(name).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; choose from {list(PROFILES)}")
    return key, PROFILES[key]


def select_buys(pred, prob_downside, profile):
    """Index of stocks to BUY for one date's cross-section.

    Keep only stocks within the profile's risk tolerance, then BUY the
    PORTFOLIO_SIZE best-ranked of those. If fewer qualify, the empty slots
    are held in cash.

    Earlier versions (see the PR) were "top 20% of the universe AND within
    tolerance" (conservative sat in cash 59% of months) and "top 20% of the
    eligible stocks" (conservative held ~3 stocks, so concentration added
    back the risk the filter removed).
    """
    _, rules = get_profile(profile)
    eligible = pred[prob_downside <= rules["max_risk"]]
    return eligible.nlargest(PORTFOLIO_SIZE).index


def assign_actions(pred, prob_downside, profile):
    """BUY / HOLD / AVOID for every stock in one date's cross-section."""
    _, rules = get_profile(profile)
    return_pct = pred.rank(pct=True)
    actions = pd.Series("HOLD", index=pred.index)
    avoid = (prob_downside > rules["max_risk"] + RISK_MARGIN) | (return_pct < AVOID_PERCENTILE)
    actions[avoid] = "AVOID"
    actions[select_buys(pred, prob_downside, profile)] = "BUY"
    return actions
