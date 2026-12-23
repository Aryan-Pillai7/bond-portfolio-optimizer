# Checks how portfolios react to cash flows, rating changes and price moves.

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from bondopt.guidelines import load_guidelines, parse_guidelines
from bondopt.rebalance import CashFlow, EventError, Market, PriceMove, RatingChange, Rebalancer, load_events, summarize
from bondopt.trading import Account
from bondopt.universe import RATING_SPREAD

ROOT = Path(__file__).parents[1]
CORE = load_guidelines(ROOT / "guidelines" / "core_muni.yaml")
NOON = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def start(universe):
    engine = Rebalancer(Market(universe), Account.from_cash(universe, 500), CORE)
    engine.handle()
    return engine


@pytest.fixture
def engine(start, tmp_path):
    return Rebalancer(start.market, start.account, CORE, tmp_path / "logs" / "log.jsonl", clock=lambda: NOON)


def test_building_from_cash(start):
    record = start.records[0]
    assert record.status == "traded" and record.after.broken_limits == []
    assert record.before.bonds_held == 0 and record.after.bonds_held > 100
    assert record.after.tracking_error_bp < 20 < record.before.tracking_error_bp


def test_downgrade_breaks_a_limit_and_rebalancing_repairs_it(engine):
    df = engine.market.bonds
    w = engine.account.weights(df)
    issuer = w[df["rating"] == "A"].groupby(df["issuer"]).sum().idxmax()
    record = engine.handle(RatingChange(issuer=issuer, rating="BBB"))
    assert "rating BBB" in record.before.broken_limits
    assert record.after.broken_limits == [] and record.status == "traded"
    sold = engine.last_trades[engine.last_trades["side"] == "SELL"].index
    assert (engine.market.bonds.loc[sold, "rating"] == "BBB").any()
    assert record.turnover_pct < 15


def test_rating_change_moves_only_that_issuer(universe):
    issuer = universe.loc[universe["rating"] == "AA", "issuer"].iloc[0]
    after = Market(universe).after(RatingChange(issuer=issuer, rating="BBB")).bonds
    own = universe["issuer"] == issuer
    pd.testing.assert_frame_equal(after[~own], universe[~own])
    assert (after.loc[own, "rating"] == "BBB").all()
    assert (after.loc[own, "dirty_price"] < universe.loc[own, "dirty_price"]).all()
    widened = after.loc[own, "spread"] - universe.loc[own, "spread"]
    assert np.allclose(widened, RATING_SPREAD["BBB"] - RATING_SPREAD["AA"])


def test_price_move_matches_duration(universe):
    after = Market(universe).after(PriceMove(rates_bp=1)).bonds
    change = after["dirty_price"] / universe["dirty_price"] - 1
    assert np.allclose(change, -universe["duration"] * 1e-4, rtol=0.01)
    wider = Market(universe).after(PriceMove(spreads_bp={"BBB": 50})).bonds
    fell = wider["dirty_price"] < universe["dirty_price"]
    assert (fell == (universe["rating"] == "BBB")).all()


def test_cash_flows_reach_the_market_and_back(engine):
    value = engine.account.value(engine.market.bonds)
    added = engine.handle(CashFlow(amount_musd=25))
    assert added.before.value_musd == pytest.approx(value + 25, abs=1e-3)
    assert added.after.value_musd == pytest.approx(value + 25 - added.cost_musd, abs=1e-3)
    assert added.after.cash_musd <= 0.0101 * added.after.value_musd
    taken = engine.handle(CashFlow(amount_musd=-40))
    assert "cash is negative" in taken.before.broken_limits
    assert taken.after.broken_limits == [] and taken.after.cash_musd >= 0


def test_a_quiet_day_needs_almost_nothing(engine):
    assert engine.handle().turnover_pct < 0.5


def test_impossible_rules_block_trading_and_say_why(start, tmp_path):
    rules = parse_guidelines("name: T\nrating: {groups: {AAA: {min: 60%}, AA: {min: 60%}}}")
    engine = Rebalancer(start.market, start.account, rules, tmp_path / "log.jsonl")
    record = engine.handle(PriceMove(rates_bp=10))
    assert record.status == "blocked" and record.trades == 0 and record.cost_musd == 0
    assert "rating AAA at least 60%" in record.explanation and "rating AA at least 60%" in record.explanation
    pd.testing.assert_series_equal(engine.account.par, start.account.par)
    assert engine.market is not start.market
    assert "blocked" in summarize(record)


@pytest.mark.parametrize("event, message", [
    (RatingChange(issuer="NOBODY", rating="A"), "unknown issuer"),
    (CashFlow(amount_musd=-10_000), "larger than the portfolio"),
])
def test_invalid_events_change_nothing(engine, event, message):
    market, account = engine.market, engine.account
    with pytest.raises(EventError, match=message):
        engine.handle(event)
    assert engine.market is market and engine.account is account
    assert engine.records == [] and not engine.log_path.exists()


def test_repeating_a_rating_is_refused(engine):
    row = engine.market.bonds.iloc[0]
    with pytest.raises(EventError, match="already rated"):
        engine.handle(RatingChange(issuer=row["issuer"], rating=row["rating"]))


@pytest.mark.parametrize("build", [
    lambda: CashFlow(amount_musd=0), lambda: CashFlow(amount_musd=float("nan")), lambda: CashFlow(amount_musd="lots"),
    lambda: RatingChange(issuer="ISS0001", rating="CCC"), lambda: PriceMove(), lambda: PriceMove(rates_bp=5000),
    lambda: PriceMove(spreads_bp={"junk": 10}), lambda: CashFlow(amount_musd=1, note="hi"),
])
def test_malformed_events_are_rejected(build):
    with pytest.raises(ValidationError):
        build()


def test_every_rebalance_is_logged(engine):
    engine.handle(CashFlow(amount_musd=5))
    engine.handle(PriceMove(rates_bp=-20))
    lines = [json.loads(line) for line in engine.log_path.read_text().splitlines()]
    assert [line["event"]["kind"] for line in lines] == ["cash_flow", "price_move"]
    assert lines[0]["time"] == "2026-01-02T12:00:00+00:00"
    assert set(lines[0]["before"]) == set(lines[0]["after"]) >= {"tracking_error_bp", "duration", "broken_limits"}


def test_events_load_from_yaml(tmp_path):
    kinds = [e.kind for e in load_events(ROOT / "examples" / "events.yaml")]
    assert kinds == ["cash_flow", "rating_change", "price_move", "cash_flow"]
    bad = tmp_path / "bad.yaml"
    for text, message in [
        ("- {kind: cash_flow, amount_musd: 5}\n- {kind: rating_change, issuer: X, rating: Z}", "event 2"),
        ("- {kind: flood}", "event 1"), ("- [", "not valid YAML"), ("", "bad.yaml"),
    ]:
        bad.write_text(text)
        with pytest.raises(EventError, match=message):
            load_events(bad)
