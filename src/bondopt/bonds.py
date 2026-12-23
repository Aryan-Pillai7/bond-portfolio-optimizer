# Bond maths: prices, yields, duration, convexity and key-rate durations.

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZeroCurve:
    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self):
        if len(self.tenors) != len(self.rates) or not self.tenors:
            raise ValueError("tenors and rates must be non-empty and the same length")
        if self.tenors[0] <= 0 or np.any(np.diff(self.tenors) <= 0):
            raise ValueError("tenors must be positive and strictly increasing")

    def rate(self, t):
        return np.interp(t, self.tenors, self.rates)
