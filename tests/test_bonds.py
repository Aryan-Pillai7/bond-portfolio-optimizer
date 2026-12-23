# Checks bond maths against hand calculations and repricing.

import pytest

from bondopt.bonds import Bond


def test_price_matches_hand_calculation():
    assert Bond(0.06, 1).dirty_price(0.08) == pytest.approx(3 / 1.04 + 103 / 1.0816)
    assert Bond(0.06, 1).dirty_price(0.08) == pytest.approx(98.1139, abs=1e-4)


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("rate", [0.0, 0.03, 0.05])
def test_coupon_equal_to_yield_prices_at_par(rate, freq):
    assert Bond(rate, 10, freq).clean_price(rate) == pytest.approx(100, abs=1e-9)


def test_part_period_cash_flows_and_accrued():
    b = Bond(0.05, 1.7)
    t, cf = b.cash_flows()
    assert t == pytest.approx([0.2, 0.7, 1.2, 1.7])
    assert cf == pytest.approx([2.5, 2.5, 2.5, 102.5])
    assert b.accrued == pytest.approx(1.5)
    assert b.dirty_price(0.04) - b.clean_price(0.04) == pytest.approx(1.5)


@pytest.mark.parametrize("args", [(0.05, 0), (0.05, -1), (-0.01, 5), (5, 10), (0.05, 5, 3)])
def test_bad_bonds_are_rejected(args):
    with pytest.raises(ValueError):
        Bond(*args)
