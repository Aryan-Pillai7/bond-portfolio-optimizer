# Checks costs, liquidity, lot sizes and cash after trading.

import numpy as np
import pandas as pd
import pytest

from bondopt.guidelines import GuidelineError, parse_guidelines
from bondopt.limits import ExposureLimit, GroupLimit, PositionLimit
from bondopt.optimizer import InfeasibleError
from bondopt.trading import Account, TradingRules, plan_trades
from test_optimizer import LIMITS

RULES = TradingRules()


@pytest.fixture(scope="module")
def built(universe, benchmark, risk):
    return plan_trades(universe, benchmark, risk, LIMITS, Account.from_cash(universe, 500), RULES)


def money(df, account):
    return account.par * df["dirty_price"] / 100


def test_cost_matches_hand_calculation():
    df = pd.DataFrame({"dirty_price": [102.0], "rating": ["A"], "amount_musd": [40.0]})
    assert RULES.cost(df, [2.0]).sum() == pytest.approx(2.04 * 0.0020)
    assert RULES.cost(df, [-2.0]).sum() == pytest.approx(2.04 * 0.0020)
    assert RULES.cost(df, [4.0]).sum() > 2 * RULES.cost(df, [2.0]).sum()


def test_every_position_is_whole_lots_and_big_enough(built):
    held = built.account.par[built.account.par > 0]
    assert np.allclose(held / RULES.lot_musd, np.round(held / RULES.lot_musd))
    assert held.min() >= RULES.min_position_musd - 1e-9


def test_trades_stay_within_liquidity_limits(universe, built):
    share = built.trades["par_musd"] / universe.loc[built.trades.index, "amount_musd"]
    assert share.max() <= RULES.max_issue_share + 1e-9


def test_limits_hold_after_trading(universe, benchmark, built):
    w = built.account.weights(universe)
    tol = 1e-5
    assert w.max() <= 0.02 + tol
    assert abs(w @ universe["duration"] - benchmark @ universe["duration"]) <= 0.25 + tol
    for column, cap in [("issuer", 0.02), ("state", 0.15)]:
        assert w.groupby(universe[column]).sum().max() <= cap + tol
    assert w[universe["rating"] == "BBB"].sum() <= 0.05 + tol
    assert w[universe["amount_musd"] < 20].sum() == 0


def test_no_money_appears_or_vanishes(universe, built):
    account = built.account
    assert money(universe, account).sum() + account.cash + built.cost == pytest.approx(500)
    assert built.cost == pytest.approx(RULES.cost(universe, account.par).sum())
    assert 0 <= account.cash <= 0.0101 * 500


def test_lots_cost_little_tracking_and_need_far_fewer_bonds(built):
    assert built.ideal.tracking_error <= built.tracking_error * 1.001
    assert built.tracking_error < 1.10 * built.ideal.tracking_error
    assert (built.account.par > 0).sum() < 0.6 * len(built.ideal.holdings)


def test_same_inputs_same_trades(universe, benchmark, risk, built):
    again = plan_trades(universe, benchmark, risk, LIMITS, Account.from_cash(universe, 500), RULES)
    pd.testing.assert_series_equal(again.account.par, built.account.par)


def test_a_finished_portfolio_is_left_alone(universe, benchmark, risk, built):
    again = plan_trades(universe, benchmark, risk, LIMITS, built.account, RULES)
    assert again.turnover < 0.005


def test_new_cash_is_invested_and_withdrawals_are_funded(universe, benchmark, risk, built):
    for flow in (25, -25):
        account = Account(built.account.par, built.account.cash + flow)
        plan = plan_trades(universe, benchmark, risk, LIMITS, account, RULES)
        assert plan.account.cash >= 0
        assert plan.account.value(universe) == pytest.approx(account.value(universe) - plan.cost)
        assert 0.04 < plan.turnover < 0.15
        assert np.allclose(plan.trades["par_musd"] / 0.1, np.round(plan.trades["par_musd"] / 0.1))


def test_disliking_costs_more_means_trading_less(universe, benchmark, risk, built):
    account = plan_trades(universe, benchmark, risk, [*LIMITS, GroupLimit("sector", "Housing", high=0.06)],
                          Account.from_cash(universe, 500), RULES).account
    low, high = (plan_trades(universe, benchmark, risk, LIMITS, account, TradingRules(cost_aversion=c))
                 for c in (0.5, 100))
    assert high.turnover < low.turnover and high.cost < low.cost
    assert high.tracking_error > low.tracking_error


def test_a_position_too_big_to_sell_at_once_is_reduced_not_dropped(universe, benchmark, risk, built):
    par = built.account.par.copy()
    bond = universe.index[(universe["amount_musd"].between(20, 21))][0]
    par[bond] = 9.0
    plan = plan_trades(universe, benchmark, risk, LIMITS, Account(par, built.account.cash), RULES)
    assert 9.0 - plan.account.par[bond] <= 0.2 * universe.at[bond, "amount_musd"] + 1e-9
    assert plan.account.par[bond] > 0


def test_a_holding_that_stops_being_eligible_may_be_kept_but_not_increased(universe, benchmark, risk, built):
    smaller = universe.copy()
    bond = built.account.par.idxmax()
    smaller.loc[bond, "amount_musd"] = 15.0
    plan = plan_trades(smaller, benchmark, risk, LIMITS, built.account, RULES)
    assert plan.account.par[bond] <= built.account.par[bond]


def test_small_accounts_get_a_clear_message(universe, benchmark, risk):
    with pytest.raises(InfeasibleError, match="smaller minimum position"):
        plan_trades(universe, benchmark, risk, LIMITS, Account.from_cash(universe, 45), RULES)


def test_impossible_limits_are_infeasible(small):
    df, benchmark, risk = small
    with pytest.raises(InfeasibleError):
        plan_trades(df, benchmark, risk, [PositionLimit(0.005)], Account.from_cash(df, 20), RULES)


@pytest.mark.parametrize("change", [
    {"min_position_musd": 0.25}, {"lot_musd": 0}, {"max_issue_share": 0}, {"max_issue_share": 1.5},
    {"min_cash": 0.02}, {"min_position_musd": 0.05},
])
def test_bad_trading_rules_are_rejected(change):
    with pytest.raises(ValueError):
        TradingRules(**change)


def test_bad_accounts_are_rejected(small):
    df, benchmark, risk = small
    good = Account.from_cash(df, 100)
    short, missing = good.par.copy(), good.par.copy()
    short.iloc[0], missing.iloc[0] = -1, np.nan
    for account in (Account(short, 100), Account(missing, 100), Account(good.par, 0), Account(good.par, np.nan),
                    Account(good.par.iloc[1:], 100)):
        with pytest.raises(ValueError):
            plan_trades(df, benchmark, risk, [], account)


def test_trading_rules_come_from_yaml():
    text = "name: T\ntrading: {lot_musd: 0.5, min_position_musd: 2, max_issue_share: 10%}"
    rules = parse_guidelines(text).trading.to_rules()
    assert (rules.lot_musd, rules.min_position_musd, rules.max_issue_share) == (0.5, 2, 0.10)
    assert parse_guidelines("name: T").trading.to_rules() == TradingRules()
    with pytest.raises(GuidelineError, match="whole number of lots"):
        parse_guidelines("name: T\ntrading: {lot_musd: 0.3, min_position_musd: 1}")


def test_limits_in_years_hold_as_tightly_as_limits_in_percent(universe, benchmark, risk):
    limits = [ExposureLimit("duration", low=8.0, high=8.05), ExposureLimit("krd_10y", low=3.0, high=3.05),
              ExposureLimit("yield", low=0.0385)]
    plan = plan_trades(universe, benchmark, risk, limits, Account.from_cash(universe, 500))
    w = plan.account.weights(universe)
    assert 8.0 - 1e-4 <= w @ universe["duration"] <= 8.05 + 1e-4
    assert 3.0 - 1e-4 <= w @ universe["krd_10y"] <= 3.05 + 1e-4
    assert w @ universe["yield"] >= 0.0385 - 1e-6


def test_a_position_slightly_over_its_limit_is_trimmed(universe, benchmark, risk, built):
    held = built.account.weights(universe)
    bond = held.idxmax()
    cap = held[bond] - 1e-5
    assert cap > held[held.index != bond].max() - 1e-3
    limits = [PositionLimit(cap) if isinstance(limit, PositionLimit) else limit for limit in LIMITS]
    plan = plan_trades(universe, benchmark, risk, limits, built.account, RULES)
    assert plan.account.weights(universe)[bond] <= cap + 1e-6
    assert plan.account.par[bond] < built.account.par[bond]


def test_liquidity_is_named_when_it_is_the_only_obstacle(universe, benchmark, risk):
    with pytest.raises(InfeasibleError, match="not at once: only 20% of each issue"):
        plan_trades(universe, benchmark, risk, [], Account.from_cash(universe, 20_000), RULES)


def test_a_limit_of_zero_means_none_at_all(universe, benchmark, risk):
    limits = [*LIMITS, GroupLimit("state", "IL", high=0.0)]
    plan = plan_trades(universe, benchmark, risk, limits, Account.from_cash(universe, 500), RULES)
    assert plan.account.par[universe["state"] == "IL"].sum() == 0
