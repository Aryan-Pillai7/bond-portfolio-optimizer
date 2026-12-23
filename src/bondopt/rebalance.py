# Applies market events to a portfolio, rebalances it and logs the result.

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator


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


Event = CashFlow | RatingChange | PriceMove
_EVENTS = TypeAdapter(list[Annotated[Event, Field(discriminator="kind")]])


def load_events(path):
    path = Path(path)
    try:
        return _EVENTS.validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))
    except yaml.YAMLError as error:
        raise EventError(f"{path.name}: not valid YAML: {error}") from None
    except ValidationError as error:
        text = "; ".join(
            f"event {e['loc'][0] + 1 if e['loc'] else '?'}: "
            f"{' > '.join(str(p) for p in e['loc'][1:])} {e['msg'].removeprefix('Value error, ')}"
            for e in error.errors())
        raise EventError(f"{path.name}: {text}") from None
