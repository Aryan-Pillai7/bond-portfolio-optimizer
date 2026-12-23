# Checks that liability-matched portfolios keep the surplus steady.

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bondopt.bonds import ZeroCurve
from bondopt.guidelines import GuidelineError, load_guidelines, parse_guidelines
from bondopt.liability import LiabilitySchedule, liability_target, match_liability
from bondopt.optimizer import InfeasibleError
from bondopt.rebalance import CashFlow, Market, PriceMove, Rebalancer
from bondopt.scenarios import run_liability_scenarios
from bondopt.trading import Account
from bondopt.universe import CURVE, KEY_TENORS, KRD_COLUMNS

PENSION = load_guidelines(Path(__file__).parents[1] / "guidelines" / "pension.yaml")
SCHEDULE = PENSION.liabilities.to_schedule()
FLAT = ZeroCurve((1, 30), (0.03, 0.03))


@pytest.fixture(scope="module")
def matched(universe, risk):
    account = Account.from_cash(universe, 280)
    return match_liability(universe, SCHEDULE, risk, PENSION.to_limits(universe), account, PENSION.trading.to_rules())


def test_value_and_durations_by_hand():
    one = LiabilitySchedule((10,), (100,))
    assert one.value(FLAT) == pytest.approx(100 * np.exp(-0.3))
    assert one.key_rate_durations(FLAT) == pytest.approx([0, 0, 0, 10, 0, 0])
    between = LiabilitySchedule((15,), (100,)).key_rate_durations(FLAT)
    assert between == pytest.approx([0, 0, 0, 7.5, 7.5, 0])


def test_durations_match_revaluing_the_payments():
    h = 1e-5
    for k in range(len(KEY_TENORS)):
        bump = lambda d: replace(CURVE, rates=tuple(r + d * (i == k) for i, r in enumerate(CURVE.rates)))
        slope = (SCHEDULE.value(bump(-h)) - SCHEDULE.value(bump(h))) / (2 * h * SCHEDULE.value())
        assert SCHEDULE.key_rate_durations()[k] == pytest.approx(slope, abs=1e-5)


def test_dollar_sensitivity_matches_at_every_key_rate(universe, matched):
    account = matched.account
    assets = account.weights(universe) @ universe[list(KRD_COLUMNS)] * account.value(universe)
    owed = SCHEDULE.key_rate_durations() * SCHEDULE.value()
    assert np.abs(assets.to_numpy() - owed).max() / account.value(universe) <= 0.1 + 0.02


def test_other_limits_still_hold(universe, matched):
    w = matched.account.weights(universe)
    assert w.max() <= 0.03 + 1e-5
    assert w.groupby(universe["issuer"]).sum().max() <= 0.04 + 1e-5
    assert w[universe["rating"] == "BBB"].sum() <= 0.05 + 1e-5
    assert matched.account.cash >= 0


def test_surplus_barely_moves_when_rates_do(universe, matched):
    results = run_liability_scenarios(universe, matched.account, SCHEDULE).set_index("scenario")
    big = results[results["liability_musd"].abs() > 15].drop(index="Credit scare", errors="ignore")
    assert len(big) >= 5
    assert (big["surplus_musd"].abs() < 0.04 * big["liability_musd"].abs()).all()


def test_matching_beats_tracking_the_market(universe, benchmark, matched):
    value = matched.account.value(universe)
    market = Account(benchmark * value / universe["dirty_price"] * 100, 0.0)
    ours = run_liability_scenarios(universe, matched.account, SCHEDULE)["surplus_musd"].iloc[:7].abs().sum()
    theirs = run_liability_scenarios(universe, market, SCHEDULE)["surplus_musd"].iloc[:7].abs().sum()
    assert ours < 0.5 * theirs


def test_more_assets_need_less_duration(universe, risk):
    needed = [liability_target(SCHEDULE, risk, assets)[1].sum() for assets in (260, 280, 400)]
    assert needed == sorted(needed, reverse=True)
    assert needed[0] / needed[2] == pytest.approx(400 / 260)


def test_payments_too_far_away_are_infeasible(universe, risk):
    far = LiabilitySchedule((30,), (500,))
    with pytest.raises(InfeasibleError):
        match_liability(universe, far, risk, [], Account.from_cash(universe, far.value()))


def test_rebalancer_follows_the_liability(universe):
    engine = Rebalancer(Market(universe), Account.from_cash(universe, 280), PENSION)
    built = engine.handle()
    assert built.status == "traded" and built.after.broken_limits == []
    assert built.after.duration == pytest.approx(built.after.target_duration, abs=0.5)
    for event in (PriceMove(rates_bp=75), CashFlow(amount_musd=-15)):
        record = engine.handle(event)
        assert record.status == "traded" and record.after.broken_limits == []
        assert record.after.duration == pytest.approx(record.after.target_duration, abs=0.5)


@pytest.mark.parametrize("years, amounts", [((), ()), ((1, 2), (5,)), ((0,), (5,)), ((3,), (-5,))])
def test_bad_schedules_are_rejected(years, amounts):
    with pytest.raises(ValueError):
        LiabilitySchedule(years, amounts)


@pytest.mark.parametrize("text, message", [
    ("name: T\nliabilities: {payments: []}", "liabilities > payments"),
    ("name: T\nliabilities: {payments: [{year: 5}]}", "liabilities > payments > 0 > amount_musd"),
    ("name: T\nduration: {band: 1}\nliabilities: {payments: [{year: 5, amount_musd: 1}]}", "cannot be used with liabilities"),
    ("name: T\nsector: {band: 5%}\nliabilities: {payments: [{year: 5, amount_musd: 1}]}", "cannot be used with liabilities"),
])
def test_yaml_mistakes_are_explained(text, message):
    with pytest.raises(GuidelineError) as error:
        parse_guidelines(text)
    assert message in str(error.value)
