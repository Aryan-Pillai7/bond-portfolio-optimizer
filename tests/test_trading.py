# Checks costs, liquidity, lot sizes and cash after trading.

import pandas as pd
import pytest

from bondopt.trading import TradingRules

RULES = TradingRules()


def test_cost_matches_hand_calculation():
    df = pd.DataFrame({"dirty_price": [102.0], "rating": ["A"], "amount_musd": [40.0]})
    assert RULES.cost(df, [2.0]).sum() == pytest.approx(2.04 * 0.0020)
    assert RULES.cost(df, [-2.0]).sum() == pytest.approx(2.04 * 0.0020)
    assert RULES.cost(df, [4.0]).sum() > 2 * RULES.cost(df, [2.0]).sum()


@pytest.mark.parametrize("change", [
    {"min_position_musd": 0.25}, {"lot_musd": 0}, {"max_issue_share": 0}, {"max_issue_share": 1.5},
    {"min_cash": 0.02}, {"min_position_musd": 0.05},
])
def test_bad_trading_rules_are_rejected(change):
    with pytest.raises(ValueError):
        TradingRules(**change)
