# Turns ideal weights into whole-lot trades within cost and liquidity limits.

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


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
