# Reprices portfolios under stress tests.

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .bonds import Bond
from .universe import CURVE, KEY_TENORS


@dataclass(frozen=True)
class Scenario:
    name: str
    rates_bp: tuple[float, ...]
    spreads_bp: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.rates_bp) != len(KEY_TENORS):
            raise ValueError(f"give one rate change for each of {KEY_TENORS}")

    def curve(self, base=CURVE):
        moves = np.interp(base.tenors, KEY_TENORS, self.rates_bp) / 1e4
        return replace(base, rates=tuple(np.array(base.rates) + moves))


STRESS = (
    Scenario("Rates up 1%", (100,) * 6),
    Scenario("Rates down 1%", (-100,) * 6),
    Scenario("Curve steepens", (-50, -40, -20, 0, 35, 50)),
    Scenario("Curve flattens", (50, 40, 20, 0, -35, -50)),
    Scenario("Credit scare", (-25,) * 6, {"AAA": 10, "AA": 30, "A": 75, "BBB": 200}),
)


def bond_returns(df, scenario, curve=CURVE):
    moved = scenario.curve(curve)
    spread = df["spread"] + df["rating"].map(scenario.spreads_bp).astype(float).fillna(0) / 1e4
    price = [Bond(c, m).curve_price(moved, s) for c, m, s in zip(df["coupon"], df["maturity"], spread)]
    return pd.Series(price, index=df.index) / df["dirty_price"] - 1


def run_scenarios(df, weights, benchmark, scenarios=STRESS, curve=CURVE):
    rows = []
    for s in scenarios:
        r = bond_returns(df, s, curve)
        mine, theirs = float(weights @ r) * 100, float(benchmark @ r) * 100
        rows.append((s.name, mine, theirs, mine - theirs))
    return pd.DataFrame(rows, columns=["scenario", "portfolio_pct", "benchmark_pct", "difference_pct"])
