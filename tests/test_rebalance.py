# Checks how portfolios react to cash flows, rating changes and price moves.

from pathlib import Path

import pytest
from pydantic import ValidationError

from bondopt.rebalance import CashFlow, EventError, PriceMove, RatingChange, load_events

ROOT = Path(__file__).parents[1]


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
