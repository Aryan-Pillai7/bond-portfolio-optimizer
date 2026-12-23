# Turns ideal weights into whole-lot trades within cost and liquidity limits.

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

from .optimizer import BP, InfeasibleError

MARGIN = 1e-5


@dataclass(frozen=True)
class TradingRules:
    lot_musd: float = 0.1
    min_position_musd: float = 1.0
    max_issue_share: float = 0.20
    min_cash: float = 0.003
    max_cash: float = 0.010
    half_spread: dict = field(default_factory=lambda: {"AAA": 0.0008, "AA": 0.0010, "A": 0.0015, "BBB": 0.0025})
    impact: float = 0.01
    cost_aversion: float = 5.0

    def __post_init__(self):
        lots = self.min_position_musd / self.lot_musd if self.lot_musd > 0 else 0
        if lots < 1 or abs(lots - round(lots)) > 1e-9:
            raise ValueError("the minimum position must be a whole number of lots")
        if not 0 < self.max_issue_share <= 1:
            raise ValueError("max_issue_share must be between 0 and 1")
        if not 0 <= self.min_cash < self.max_cash < 1:
            raise ValueError("cash limits must satisfy 0 <= min_cash < max_cash < 1")

    def cost(self, df, traded_par):
        par = np.abs(np.asarray(traded_par, dtype=float))
        value = par * df["dirty_price"].to_numpy() / 100
        rate = df["rating"].map(self.half_spread).to_numpy(dtype=float) + self.impact * par / df["amount_musd"].to_numpy()
        return value * rate


@dataclass(frozen=True)
class Account:
    par: pd.Series
    cash: float

    @classmethod
    def from_cash(cls, df, cash):
        return cls(pd.Series(0.0, index=df.index, name="par"), float(cash))

    def value(self, df):
        return float(self.par @ df["dirty_price"] / 100 + self.cash)

    def weights(self, df):
        return (self.par * df["dirty_price"] / 100 / self.value(df)).rename("weight")

    def check(self, df):
        if not self.par.index.equals(df.index):
            raise ValueError("the account and the bond table list different bonds")
        if not np.isfinite(self.par).all() or (self.par < 0).any() or not np.isfinite(self.cash):
            raise ValueError("holdings must be finite and not negative")
        if self.value(df) <= 0:
            raise ValueError("the account has no money in it")


def _round_to_lots(wanted, held, unit, floor, ceiling, chosen, risk, compiled, invested, rules):
    lot = rules.lot_musd
    par = np.where(chosen, wanted, 0.0)
    whole = np.abs(held / lot - np.round(held / lot)) < 1e-6
    big_enough = held >= rules.min_position_musd - 1e-9
    margin = np.minimum(MARGIN * compiled.size, (compiled.high - compiled.low) / 4)
    margin_high = np.where(compiled.high > margin, margin, 0) if len(margin) else margin
    allowed = held * unit <= ceiling + 1e-9
    settled = chosen & whole & big_enough & allowed & (np.abs(wanted - held) < lot / 2)

    nothing = np.zeros_like(settled)
    for frozen, reach in ((settled, 1), (nothing, 1), (nothing, 5), (nothing, 25)):
        free = np.flatnonzero(chosen & ~frozen)
        base = np.where(frozen, held, 0.0)
        if not len(free):
            if compiled.breaches(base * unit, 1e-6, held * unit, cash=1 - float(base @ unit)):
                continue
            return base
        near = np.floor(wanted[free] / lot + 1e-6)
        fewest = np.maximum(round(rules.min_position_musd / lot), np.ceil(floor[free] / (lot * unit[free]) - 1e-6))
        most = np.floor(ceiling[free] / (lot * unit[free]) + 1e-6)
        if (fewest > most).any():
            raise InfeasibleError("a position cannot be both within its limit and a whole number of lots")
        lots = cp.Variable(len(free), integer=True)
        w = cp.multiply(lot * unit[free], lots)
        fixed = base * unit
        gap = BP * (risk.loadings[free].T @ w + risk.loadings.T @ (fixed - par * unit))
        own = BP * cp.multiply(risk.specific[free], w - par[free] * unit[free])
        A = compiled.A[:, free]
        done = compiled.A @ fixed
        constraints = [
            lots >= np.clip(near - reach, fewest, most), lots <= np.clip(near + 1 + reach, fewest, most),
            cp.sum(w) + fixed.sum() >= invested[0], cp.sum(w) + fixed.sum() <= invested[1],
        ]
        high = np.flatnonzero(np.isfinite(compiled.high))
        low = np.flatnonzero(np.isfinite(compiled.low))
        if len(high):
            constraints.append(A[high] @ w <= compiled.high[high] - done[high] - margin_high[high])
        if len(low):
            constraints.append(A[low] @ w >= compiled.low[low] - done[low] + margin[low])
        problem = cp.Problem(cp.Minimize(cp.norm1(gap) + cp.norm1(own)), constraints)
        problem.solve(solver=cp.HIGHS, mip_abs_gap=1.0, mip_rel_gap=0.3, time_limit=60.0, random_seed=1)
        if lots.value is not None:
            out = base.copy()
            out[free] = np.round(lots.value) * lot
            return out
    raise InfeasibleError("the limits can be met, but not with whole lots")
