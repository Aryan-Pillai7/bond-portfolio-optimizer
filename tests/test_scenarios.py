# Checks scenario returns against duration and convexity.

import numpy as np
import pytest

from bondopt.optimizer import optimize
from bondopt.scenarios import HISTORICAL, STRESS, TREASURY, Scenario, bond_returns, run_scenarios
from bondopt.universe import CURVE
from test_optimizer import LIMITS


@pytest.fixture(scope="module")
def results(universe, benchmark, risk):
    weights = optimize(universe, benchmark, risk, LIMITS).weights
    return run_scenarios(universe, weights, benchmark).set_index("scenario")


def test_nothing_happens_in_a_quiet_scenario(universe):
    assert np.allclose(bond_returns(universe, Scenario("Quiet", (0,) * 6)), 0)


def test_small_moves_match_duration(universe):
    returns = bond_returns(universe, Scenario("Tiny", (1,) * 6))
    assert np.allclose(returns, -universe["duration"] * 1e-4, rtol=0.01)


def test_large_moves_need_convexity_too(universe):
    actual = bond_returns(universe, Scenario("Up", (100,) * 6))
    straight = -universe["duration"] * 0.01
    curved = straight + universe["convexity"] * 0.01**2 / 2
    assert (actual > straight).all()
    assert np.abs(actual - curved).mean() < 0.15 * np.abs(actual - straight).mean()


def test_history_is_the_difference_between_the_published_curves():
    rises = next(s for s in HISTORICAL if "2022" in s.name)
    assert rises.rates_bp == (421, 372, 299, 262, 254, 239)
    assert all(len(rates) == 6 for rates in TREASURY.values())
    assert rises.curve().rates[0] == pytest.approx(CURVE.rates[0] + 0.0421)


def test_portfolio_stays_close_to_the_benchmark_when_rates_move(results):
    rate_moves = results.drop(index="Credit scare")
    assert rate_moves["benchmark_pct"].abs().max() > 15
    assert rate_moves["difference_pct"].abs().max() < 0.10


def test_holding_less_bbb_helps_in_a_credit_scare(results):
    assert results.loc["Credit scare", "difference_pct"] > 0


def test_direction_of_each_scenario(results):
    returns = results["benchmark_pct"]
    assert returns["Rates up 1%"] < 0 < returns["Rates down 1%"]
    assert returns["Taper tantrum, May-Sep 2013"] < 0 < returns["Covid rally, Feb-Mar 2020"]
    assert len(results) == len(HISTORICAL) + len(STRESS)


def test_bad_scenario_is_rejected():
    with pytest.raises(ValueError):
        Scenario("Short", (10, 20))
