# Checks how portfolios react to cash flows, rating changes and price moves.


import pytest
from pydantic import ValidationError

from bondopt.rebalance import CashFlow, PriceMove, RatingChange


@pytest.mark.parametrize("build", [
    lambda: CashFlow(amount_musd=0), lambda: CashFlow(amount_musd=float("nan")), lambda: CashFlow(amount_musd="lots"),
    lambda: RatingChange(issuer="ISS0001", rating="CCC"), lambda: PriceMove(), lambda: PriceMove(rates_bp=5000),
    lambda: PriceMove(spreads_bp={"junk": 10}), lambda: CashFlow(amount_musd=1, note="hi"),
])
def test_malformed_events_are_rejected(build):
    with pytest.raises(ValidationError):
        build()
