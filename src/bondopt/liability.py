# Matches a portfolio to a schedule of future payments.

from dataclasses import dataclass

import numpy as np

from .bonds import hat_weights
from .limits import ExposureLimit
from .risk import Target
from .trading import TradingRules, plan_trades
from .universe import CURVE, KEY_TENORS, KRD_COLUMNS


@dataclass(frozen=True)
class LiabilitySchedule:
    years: tuple[float, ...]
    amounts: tuple[float, ...]

    def __post_init__(self):
        if not self.years or len(self.years) != len(self.amounts):
            raise ValueError("give one amount for each year")
        if min(self.years) <= 0 or min(self.amounts) <= 0:
            raise ValueError("years and amounts must be positive")

    def value(self, curve=CURVE):
        t = np.array(self.years, dtype=float)
        return float(np.array(self.amounts) @ np.exp(-curve.rate(t) * t))

    def key_rate_durations(self, curve=CURVE):
        t = np.array(self.years, dtype=float)
        pv = np.array(self.amounts) * np.exp(-curve.rate(t) * t)
        return hat_weights(t, KEY_TENORS).T @ (t * pv) / pv.sum()


def liability_target(schedule, risk, assets_musd, curve=CURVE):
    needed = schedule.key_rate_durations(curve) * schedule.value(curve) / assets_musd
    exposure = np.zeros(risk.loadings.shape[1])
    exposure[risk.blocks["rates"]] = -needed @ risk.rate_root
    return Target(exposure, np.zeros(risk.loadings.shape[0])), needed


def liability_limits(needed, key_rate_band=0.1):
    return [
        ExposureLimit(column, low=float(k) - key_rate_band, high=float(k) + key_rate_band)
        for column, k in zip(KRD_COLUMNS, needed)
    ]


def match_liability(df, schedule, risk, limits, account, rules=TradingRules(), key_rate_band=0.1, curve=CURVE):
    target, needed = liability_target(schedule, risk, account.value(df), curve)
    return plan_trades(df, target, risk, [*limits, *liability_limits(needed, key_rate_band)], account, rules)
