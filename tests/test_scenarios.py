# Checks scenario returns against duration and convexity.

import numpy as np
import pytest

from bondopt.optimizer import optimize
from bondopt.scenarios import Scenario, bond_returns, run_scenarios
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


def test_holding_less_bbb_helps_in_a_credit_scare(results):
    assert results.loc["Credit scare", "difference_pct"] > 0


def test_bad_scenario_is_rejected():
    with pytest.raises(ValueError):
        Scenario("Short", (10, 20))
