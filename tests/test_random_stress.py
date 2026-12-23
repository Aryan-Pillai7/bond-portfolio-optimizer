# Throws random markets, rules and events at the whole library.

import numpy as np
import pytest

from bondopt.guidelines import parse_guidelines
from bondopt.rebalance import CashFlow, Market, PriceMove, RatingChange, Rebalancer
from bondopt.trading import Account
from bondopt.universe import RATINGS, generate_universe


def random_rules(rng):
    pct = lambda low, high: f"{rng.uniform(low, high) * 100:.2f}%"
    text = f"""
name: Random
position: {{max: {pct(0.01, 0.04)}}}
issuer: {{each_max: {pct(0.015, 0.05)}}}
state: {{each_max: {pct(0.08, 0.25)}}}
rating: {{groups: {{BBB: {{max: {pct(0, 0.12)}}}, AAA: {{min: {pct(0, 0.3)}}}}}}}
eligibility: {{min_amount_musd: {rng.integers(0, 30)}}}
trading: {{lot_musd: {rng.choice([0.1, 0.25, 0.5])}, min_position_musd: {rng.choice([0.5, 1])}, cost_aversion: {rng.choice([0, 1, 5, 20])}}}
"""
    if rng.random() < 0.7:
        return parse_guidelines(text + f"duration: {{band: {rng.uniform(0.05, 1):.2f}}}\nsector: {{band: {pct(0.01, 0.08)}}}")
    years = sorted(rng.choice(range(2, 22), 6, replace=False))
    payments = ", ".join(f"{{year: {y}, amount_musd: {rng.integers(20, 80)}}}" for y in years)
    return parse_guidelines(text + f"liabilities: {{key_rate_band: 0.3, payments: [{payments}]}}")


@pytest.mark.parametrize("seed", range(100, 108))
def test_random_rules_and_events(seed):
    rng = np.random.default_rng(seed)
    df = generate_universe(int(rng.integers(400, 1200)), int(rng.integers(100, 200)), seed=seed)
    rules = random_rules(rng)
    cash = float(rng.integers(150, 1000))
    if rules.liabilities:
        cash = rules.liabilities.to_schedule().value() * rng.uniform(1, 1.3)
    engine = Rebalancer(Market(df), Account.from_cash(df, cash), rules)
    for step in range(4):
        bonds = engine.market.bonds
        issuer = rng.choice(bonds["issuer"].unique())
        rating = bonds.loc[bonds["issuer"] == issuer, "rating"].iloc[0]
        event = [
            None,
            CashFlow(amount_musd=float(rng.uniform(-0.1, 0.1)) * engine.account.value(bonds)),
            PriceMove(rates_bp=float(rng.uniform(-80, 120)), spreads_bp={"BBB": float(rng.uniform(-50, 150))}),
            RatingChange(issuer=issuer, rating=rng.choice([r for r in RATINGS if r != rating])),
        ][step]
        record = engine.handle(event)
        if record.status == "blocked":
            assert record.explanation and record.trades == 0
        else:
            assert record.after.broken_limits == []
