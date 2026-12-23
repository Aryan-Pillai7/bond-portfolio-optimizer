# Applies market events to a portfolio, rebalances it and logs the result.

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Rating = Literal["AAA", "AA", "A", "BBB"]
BasisPoints = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]


class EventError(ValueError):
    pass


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CashFlow(_Event):
    kind: Literal["cash_flow"] = "cash_flow"
    amount_musd: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _check(self):
        if self.amount_musd == 0:
            raise ValueError("amount_musd cannot be 0")
        return self


class RatingChange(_Event):
    kind: Literal["rating_change"] = "rating_change"
    issuer: str
    rating: Rating


class PriceMove(_Event):
    kind: Literal["price_move"] = "price_move"
    rates_bp: BasisPoints = 0
    spreads_bp: dict[Rating, BasisPoints] = {}

    @model_validator(mode="after")
    def _check(self):
        if not self.rates_bp and not any(self.spreads_bp.values()):
            raise ValueError("give rates_bp, spreads_bp or both")
        return self
