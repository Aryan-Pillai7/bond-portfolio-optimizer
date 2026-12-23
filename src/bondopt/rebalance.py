# Applies market events to a portfolio, rebalances it and logs the result.

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from .bonds import ZeroCurve
from .diagnostics import diagnose
from .liability import liability_limits, liability_target
from .limits import compile_limits
from .optimizer import InfeasibleError
from .risk import benchmark_target, build_risk_model
from .trading import Account, plan_trades
from .universe import CURVE, RATING_SPREAD, market_value_benchmark, price_universe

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


@dataclass(frozen=True)
class Market:
    bonds: pd.DataFrame
    curve: ZeroCurve = CURVE

    def after(self, event):
        df = self.bonds
        if isinstance(event, RatingChange):
            own = df["issuer"] == event.issuer
            if not own.any():
                raise EventError(f"unknown issuer '{event.issuer}'")
            old = df.loc[own, "rating"].iloc[0]
            if old == event.rating:
                raise EventError(f"{event.issuer} is already rated {old}")
            df = df.copy()
            df.loc[own, "rating"] = event.rating
            df.loc[own, "spread"] = (
                df.loc[own, "spread"] + RATING_SPREAD[event.rating] - RATING_SPREAD[old]).clip(lower=0)
            return Market(price_universe(df, self.curve), self.curve)
        if isinstance(event, PriceMove):
            curve = replace(self.curve, rates=tuple(r + event.rates_bp / 1e4 for r in self.curve.rates))
            move = df["rating"].map(event.spreads_bp).astype(float).fillna(0) / 1e4
            df = df.assign(spread=(df["spread"] + move).clip(lower=0))
            return Market(price_universe(df, curve), curve)
        return self


@dataclass(frozen=True)
class Metrics:
    value_musd: float
    cash_musd: float
    bonds_held: int
    tracking_error_bp: float
    duration: float
    target_duration: float
    yield_pct: float
    broken_limits: list[str]


@dataclass(frozen=True)
class Record:
    time: str
    event: dict
    status: str
    before: Metrics
    after: Metrics
    trades: int
    turnover_pct: float
    cost_musd: float
    explanation: str = ""


class Rebalancer:
    def __init__(self, market, account, guidelines, log_path=None, clock=lambda: datetime.now(timezone.utc)):
        account.check(market.bonds)
        self.market, self.account, self.guidelines = market, account, guidelines
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock
        self.records = []
        self.last_trades = pd.DataFrame()

    def handle(self, event=None):
        account, market = self.account, self.market
        if isinstance(event, CashFlow):
            account = Account(account.par, account.cash + event.amount_musd)
            if account.value(market.bonds) <= 0:
                raise EventError("the withdrawal is larger than the portfolio")
        elif event is not None:
            market = market.after(event)

        df = market.bonds
        risk = build_risk_model(df)
        limits = self.guidelines.to_limits(df)
        held = account.weights(df)
        if self.guidelines.liabilities:
            section = self.guidelines.liabilities
            target, needed = liability_target(section.to_schedule(), risk, account.value(df), market.curve)
            limits += liability_limits(needed, section.key_rate_band)
            target_duration = float(needed.sum())
        else:
            target = benchmark_target(df, market_value_benchmark(df), risk)
            target_duration = float(target.benchmark @ df["duration"])
        compiled = compile_limits(limits, df, target.benchmark)

        def metrics(account):
            return _metrics(df, target, risk, compiled, account, held, target_duration)

        before = metrics(account)
        trades, turnover, cost, explanation = pd.DataFrame(), 0.0, 0.0, ""
        rules = self.guidelines.trading.to_rules()
        try:
            plan = plan_trades(df, target, risk, limits, account, rules)
        except InfeasibleError as error:
            status = "blocked"
            finding = diagnose(df, limits, target.benchmark, invested=1 - rules.max_cash)
            explanation = str(error) if finding.feasible else str(finding)
        else:
            account, trades, turnover, cost = plan.account, plan.trades, plan.turnover, plan.cost
            status = "traded" if len(trades) else "no trades needed"

        record = Record(
            time=self.clock().isoformat(timespec="seconds"),
            event={"kind": "build"} if event is None else event.model_dump(),
            status=status, before=before,
            after=metrics(account),
            trades=len(trades), turnover_pct=round(turnover * 100, 3), cost_musd=round(cost, 6),
            explanation=explanation,
        )
        self.market, self.account, self.last_trades = market, account, trades
        self.records.append(record)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(asdict(record), allow_nan=False) + "\n")
        return record


def _metrics(df, target, risk, compiled, account, held, target_duration):
    w = account.weights(df)
    value = account.value(df)
    broken = compiled.breaches(w, 1e-4, held, cash=account.cash / value)
    return Metrics(
        value_musd=round(value, 4), cash_musd=round(account.cash, 4), bonds_held=int((account.par > 0).sum()),
        tracking_error_bp=round(risk.distance(w, target) * 1e4, 2),
        duration=round(float(w @ df["duration"]), 3), target_duration=round(target_duration, 3),
        yield_pct=round(float(w @ df["yield"]) * 100, 3),
        broken_limits=sorted(broken) + (["cash is negative"] if account.cash < -1e-9 else []),
    )


def summarize(record):
    b, a = record.before, record.after
    lines = [f"{record.event['kind'].replace('_', ' ')}: {record.status}"
             + (f" ({record.trades} trades, {record.turnover_pct:.1f}% turnover, "
                f"${record.cost_musd * 1000:,.0f}k cost)" if record.trades else "")]
    for name, x, y, unit in [
        ("Value $M", b.value_musd, a.value_musd, ".1f"), ("Cash $M", b.cash_musd, a.cash_musd, ".1f"),
        ("Bonds held", b.bonds_held, a.bonds_held, "d"),
        ("Tracking error bp", b.tracking_error_bp, a.tracking_error_bp, ".1f"),
        ("Duration", b.duration, a.duration, ".2f"), ("Yield %", b.yield_pct, a.yield_pct, ".2f"),
    ]:
        lines.append(f"  {name:18} {x:{unit}} -> {y:{unit}}")
    lines.append(f"  Broken limits      {', '.join(b.broken_limits) or 'none'} -> {', '.join(a.broken_limits) or 'none'}")
    if record.explanation:
        lines += ["  " + line for line in record.explanation.splitlines()]
    return "\n".join(lines)
