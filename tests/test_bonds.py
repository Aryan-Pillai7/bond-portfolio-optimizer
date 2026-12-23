# Checks bond maths against hand calculations and repricing.

import pytest

from bondopt.bonds import Bond, ZeroCurve


def test_price_matches_hand_calculation():
    assert Bond(0.06, 1).dirty_price(0.08) == pytest.approx(3 / 1.04 + 103 / 1.0816)
    assert Bond(0.06, 1).dirty_price(0.08) == pytest.approx(98.1139, abs=1e-4)


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("rate", [0.0, 0.03, 0.05])
def test_coupon_equal_to_yield_prices_at_par(rate, freq):
    assert Bond(rate, 10, freq).clean_price(rate) == pytest.approx(100, abs=1e-9)


def test_zero_coupon_bond_has_closed_form():
    b, y, T = Bond(0.0, 7), 0.04, 7
    assert b.dirty_price(y) == pytest.approx(100 * 1.02**-14)
    assert b.modified_duration(y) == pytest.approx(T / 1.02)
    assert b.convexity(y) == pytest.approx(T * (T + 0.5) / 1.02**2)


def test_part_period_cash_flows_and_accrued():
    b = Bond(0.05, 1.7)
    t, cf = b.cash_flows()
    assert t == pytest.approx([0.2, 0.7, 1.2, 1.7])
    assert cf == pytest.approx([2.5, 2.5, 2.5, 102.5])
    assert b.accrued == pytest.approx(1.5)
    assert b.dirty_price(0.04) - b.clean_price(0.04) == pytest.approx(1.5)


@pytest.mark.parametrize("bond", [Bond(0.05, 10), Bond(0.0, 3), Bond(0.04, 29.3), Bond(0.03, 0.2)])
@pytest.mark.parametrize("y", [-0.01, 0.0, 0.035, 0.12])
def test_yield_round_trip(bond, y):
    assert bond.yield_from_price(bond.clean_price(y)) == pytest.approx(y, abs=1e-9)


@pytest.mark.parametrize("bond", [Bond(0.05, 10), Bond(0.03, 24.6), Bond(0.0, 5)])
def test_duration_and_convexity_match_repricing(bond):
    y, h = 0.04, 1e-4
    up, mid, down = (bond.dirty_price(y + d) for d in (h, 0, -h))
    assert bond.modified_duration(y) == pytest.approx((down - up) / (2 * h * mid), rel=1e-5)
    assert bond.convexity(y) == pytest.approx((up - 2 * mid + down) / (h**2 * mid), rel=1e-4)


@pytest.mark.parametrize("args", [(0.05, 0), (0.05, -1), (-0.01, 5), (5, 10), (0.05, 5, 3)])
def test_bad_bonds_are_rejected(args):
    with pytest.raises(ValueError):
        Bond(*args)


def test_bad_curves_and_prices_are_rejected():
    with pytest.raises(ValueError):
        ZeroCurve((1, 1), (0.02, 0.03))
    with pytest.raises(ValueError):
        ZeroCurve((1, 2), (0.02,))
    with pytest.raises(ValueError):
        Bond(0.05, 5).yield_from_price(0)
