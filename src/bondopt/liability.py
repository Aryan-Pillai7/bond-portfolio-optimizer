# Matches a portfolio to a schedule of future payments.

from dataclasses import dataclass

import numpy as np

from .bonds import hat_weights
from .universe import CURVE, KEY_TENORS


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
