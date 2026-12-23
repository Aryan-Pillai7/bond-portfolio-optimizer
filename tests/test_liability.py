# Checks that liability-matched portfolios keep the surplus steady.


import numpy as np
import pytest

from bondopt.bonds import ZeroCurve
from bondopt.liability import LiabilitySchedule, match_liability
from bondopt.optimizer import InfeasibleError
from bondopt.trading import Account

FLAT = ZeroCurve((1, 30), (0.03, 0.03))


def test_value_and_durations_by_hand():
    one = LiabilitySchedule((10,), (100,))
    assert one.value(FLAT) == pytest.approx(100 * np.exp(-0.3))
    assert one.key_rate_durations(FLAT) == pytest.approx([0, 0, 0, 10, 0, 0])
    between = LiabilitySchedule((15,), (100,)).key_rate_durations(FLAT)
    assert between == pytest.approx([0, 0, 0, 7.5, 7.5, 0])


def test_payments_too_far_away_are_infeasible(universe, risk):
    far = LiabilitySchedule((30,), (500,))
    with pytest.raises(InfeasibleError):
        match_liability(universe, far, risk, [], Account.from_cash(universe, far.value()))


@pytest.mark.parametrize("years, amounts", [((), ()), ((1, 2), (5,)), ((0,), (5,)), ((3,), (-5,))])
def test_bad_schedules_are_rejected(years, amounts):
    with pytest.raises(ValueError):
        LiabilitySchedule(years, amounts)
