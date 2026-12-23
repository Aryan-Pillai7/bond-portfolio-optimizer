# Checks trading, diagnostics, rebalancing, liabilities and scenarios working together.

import time

import numpy as np
import pytest

from bondopt.diagnostics import diagnose, explain_binding
from bondopt.guidelines import parse_guidelines
from bondopt.limits import GroupLimit
from bondopt.rebalance import CashFlow, Market, PriceMove, RatingChange, Rebalancer
from bondopt.risk import build_risk_model
from bondopt.scenarios import Scenario, bond_returns, run_liability_scenarios
from bondopt.trading import Account, plan_trades
from bondopt.universe import market_value_benchmark
from test_optimizer import LIMITS

BASE = """
name: T
duration: {band: 0.25}
position: {max: 2%}
issuer: {each_max: 2%}
sector: {band: 5%}
state: {each_max: 15%}
eligibility: {min_amount_musd: 20}
"""


def test_a_price_event_and_the_same_scenario_agree(universe):
    event = PriceMove(rates_bp=60, spreads_bp={"BBB": 80})
    repriced = Market(universe).after(event).bonds["dirty_price"] / universe["dirty_price"] - 1
    scenario = bond_returns(universe, Scenario("Same", (60,) * 6, {"BBB": 80}))
    assert np.allclose(repriced, scenario)


def test_loosening_the_costliest_limit_helps_the_whole_lot_portfolio(universe, benchmark, risk):
    account = Account.from_cash(universe, 500)
    before = plan_trades(universe, benchmark, risk, LIMITS, account)
    assert "rating BBB" in explain_binding(before.ideal)[0]
    looser = [GroupLimit("rating", "BBB", high=0.07) if limit == GroupLimit("rating", "BBB", high=0.05) else limit
              for limit in LIMITS]
    after = plan_trades(universe, benchmark, risk, looser, account)
    assert after.tracking_error < 0.8 * before.tracking_error


def test_blocked_rebalance_works_again_after_following_the_advice(universe):
    clash = BASE + "rating: {groups: {AAA: {min: 60%}, AA: {min: 55%}}}"
    engine = Rebalancer(Market(universe), Account.from_cash(universe, 500), parse_guidelines(clash))
    record = engine.handle()
    assert record.status == "blocked" and "rating AAA at least 60%" in record.explanation
    engine.guidelines = parse_guidelines(BASE + "rating: {groups: {AAA: {min: 42%}, AA: {min: 55%}}}")
    assert engine.handle().status == "traded"


def test_market_events_can_create_a_conflict_that_is_then_diagnosed(universe):
    rules = parse_guidelines(BASE + "rating: {groups: {AAA: {min: 12%}}}")
    aaa = universe[universe["rating"] == "AAA"].groupby("issuer")["amount_musd"].max()
    keep = list(aaa[aaa > 40].index[:4])
    df = universe.copy()
    down = df["issuer"].isin(set(aaa.index) - set(keep))
    df.loc[down, "rating"] = "AA"
    market = Market(df)
    result = diagnose(df, rules.to_limits(df), market_value_benchmark(df))
    assert not result.feasible
    blamed = result.conflicts[0]
    assert "rating AAA at least 12%" in blamed and "each issuer at most 2%" in blamed
    engine = Rebalancer(market, Account.from_cash(df, 500), rules)
    assert engine.handle().status == "blocked"


def test_money_is_conserved_through_a_string_of_events(universe):
    rules = parse_guidelines(BASE + "rating: {groups: {BBB: {max: 6%}}}")
    engine = Rebalancer(Market(universe), Account.from_cash(universe, 500), rules)
    engine.handle()
    issuer = universe.loc[engine.account.par.idxmax(), "issuer"]
    rating = "A" if universe.loc[universe["issuer"] == issuer, "rating"].iloc[0] != "A" else "AA"
    for event in (CashFlow(amount_musd=30), PriceMove(rates_bp=-40), RatingChange(issuer=issuer, rating=rating),
                  CashFlow(amount_musd=-45), PriceMove(spreads_bp={"AA": 15, "BBB": 60})):
        par, cash, old = engine.account.par, engine.account.cash, engine.market.bonds
        value = engine.account.value(old)
        record = engine.handle(event)
        new = engine.market.bonds
        flow = event.amount_musd if isinstance(event, CashFlow) else 0
        profit = float(par @ (new["dirty_price"] - old["dirty_price"])) / 100
        assert engine.account.value(new) == pytest.approx(value + flow + profit - record.cost_musd, abs=1e-5)
        assert record.after.broken_limits == [], event
        held = engine.account.par[engine.account.par > 0]
        assert held.min() >= 1 - 1e-9 and np.allclose(held * 10, np.round(held * 10))
        assert engine.account.cash >= 0 and cash >= 0


def test_liability_rebalancing_keeps_the_surplus_steady_after_a_shock(universe):
    rules = parse_guidelines(
        "name: T\nposition: {max: 3%}\nliabilities: {key_rate_band: 0.25, payments: [{year: 5, amount_musd: 80}, "
        "{year: 10, amount_musd: 120}, {year: 15, amount_musd: 80}]}")
    schedule = rules.liabilities.to_schedule()
    engine = Rebalancer(Market(universe), Account.from_cash(universe, 230), rules)
    engine.handle()
    engine.handle(PriceMove(rates_bp=100))
    market = engine.market
    moves = run_liability_scenarios(
        market.bonds, engine.account, schedule, [Scenario("Up", (100,) * 6), Scenario("Down", (-100,) * 6)], market.curve)
    assert (moves["surplus_musd"].abs() < 0.05 * moves["liability_musd"].abs()).all()


def test_risk_model_predicts_the_size_of_rate_scenarios(universe, benchmark):
    risk = build_risk_model(universe)
    bp = 20
    exposure = -bp / 1e4 * float(benchmark @ universe["duration"])
    actual = float(benchmark @ bond_returns(universe, Scenario("Up", (bp,) * 6)))
    assert actual == pytest.approx(exposure, rel=0.02)
    assert risk.variance_by_block(benchmark)["rates"] > 0


def test_impossible_liability_bands_are_explained_quickly(universe):
    rules = parse_guidelines("name: T\nliabilities: {key_rate_band: 0.02, payments: [{year: 10, amount_musd: 100}]}")
    engine = Rebalancer(Market(universe), Account.from_cash(universe, 80), rules)
    start = time.perf_counter()
    record = engine.handle()
    assert record.status == "blocked" and "year rate sensitivity" in record.explanation
    assert time.perf_counter() - start < 15
