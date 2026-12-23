# Checks how portfolios react to cash flows, rating changes and price moves.

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from bondopt.rebalance import CashFlow, EventError, Market, PriceMove, RatingChange, load_events
from bondopt.universe import RATING_SPREAD

ROOT = Path(__file__).parents[1]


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


@pytest.mark.parametrize("build", [
    lambda: CashFlow(amount_musd=0), lambda: CashFlow(amount_musd=float("nan")), lambda: CashFlow(amount_musd="lots"),
    lambda: RatingChange(issuer="ISS0001", rating="CCC"), lambda: PriceMove(), lambda: PriceMove(rates_bp=5000),
    lambda: PriceMove(spreads_bp={"junk": 10}), lambda: CashFlow(amount_musd=1, note="hi"),
])
def test_malformed_events_are_rejected(build):
    with pytest.raises(ValidationError):
        build()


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
