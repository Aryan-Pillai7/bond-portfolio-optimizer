# Reprices portfolios under stress tests and past US Treasury moves (source: home.treasury.gov).

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .bonds import Bond
from .universe import CURVE, KEY_TENORS

TREASURY = {
    "2013-05-02": (0.11, 0.20, 0.65, 1.66, 2.44, 2.82),
    "2013-09-05": (0.16, 0.52, 1.85, 2.98, 3.64, 3.88),
    "2020-02-19": (1.47, 1.42, 1.41, 1.56, 1.86, 2.01),
    "2020-03-09": (0.31, 0.38, 0.46, 0.54, 0.87, 0.99),
    "2022-01-03": (0.40, 0.78, 1.37, 1.63, 2.05, 2.01),
    "2022-10-24": (4.61, 4.50, 4.36, 4.25, 4.59, 4.40),
}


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


def _history(name, start, end):
    return Scenario(name, tuple(round((b - a) * 100, 1) for a, b in zip(TREASURY[start], TREASURY[end])))


HISTORICAL = (
    _history("Taper tantrum, May-Sep 2013", "2013-05-02", "2013-09-05"),
    _history("Covid rally, Feb-Mar 2020", "2020-02-19", "2020-03-09"),
    _history("Rate rises, Jan-Oct 2022", "2022-01-03", "2022-10-24"),
)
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


def run_scenarios(df, weights, benchmark, scenarios=(*HISTORICAL, *STRESS), curve=CURVE):
    rows = []
    for s in scenarios:
        r = bond_returns(df, s, curve)
        mine, theirs = float(weights @ r) * 100, float(benchmark @ r) * 100
        rows.append((s.name, mine, theirs, mine - theirs))
    return pd.DataFrame(rows, columns=["scenario", "portfolio_pct", "benchmark_pct", "difference_pct"])


def run_liability_scenarios(df, account, schedule, scenarios=(*HISTORICAL, *STRESS), curve=CURVE):
    assets = account.par * df["dirty_price"] / 100
    owed = schedule.value(curve)
    rows = []
    for s in scenarios:
        gain = float(assets @ bond_returns(df, s, curve))
        more_owed = schedule.value(s.curve(curve)) - owed
        rows.append((s.name, gain, more_owed, gain - more_owed))
    return pd.DataFrame(rows, columns=["scenario", "assets_musd", "liability_musd", "surplus_musd"])
