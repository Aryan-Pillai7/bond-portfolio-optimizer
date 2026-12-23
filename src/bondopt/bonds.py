# Bond maths: prices, yields, duration, convexity and key-rate durations.

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

FACE = 100.0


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


@dataclass(frozen=True)
class Bond:
    coupon: float
    maturity: float
    freq: int = 2

    def __post_init__(self):
        if self.maturity <= 0:
            raise ValueError("maturity must be positive")
        if self.coupon < 0:
            raise ValueError("coupon cannot be negative")
        if self.coupon >= 1:
            raise ValueError("coupon is a decimal: write 5% as 0.05")
        if self.freq not in (1, 2, 4, 12):
            raise ValueError("freq must be 1, 2, 4 or 12")

    def cash_flows(self):
        n = int(np.ceil(self.maturity * self.freq - 1e-9))
        times = self.maturity - np.arange(n - 1, -1, -1) / self.freq
        amounts = np.full(n, FACE * self.coupon / self.freq)
        amounts[-1] += FACE
        return times, amounts

    @property
    def accrued(self):
        first = self.cash_flows()[0][0]
        return FACE * self.coupon * (1 / self.freq - first)

    def dirty_price(self, y):
        t, cf = self.cash_flows()
        return float(cf @ self._discount(t, y))

    def clean_price(self, y):
        return self.dirty_price(y) - self.accrued

    def yield_from_price(self, clean_price):
        if clean_price <= 0:
            raise ValueError("price must be positive")
        t, cf = self.cash_flows()
        dirty = clean_price + self.accrued
        try:
            return float(brentq(lambda y: cf @ self._discount(t, y) - dirty, -0.5, 5.0, xtol=1e-13))
        except ValueError:
            raise ValueError(f"no yield between -50% and 500% gives a price of {clean_price}") from None

    def modified_duration(self, y):
        t, cf = self.cash_flows()
        pv = cf * self._discount(t, y)
        return float((t @ pv) / pv.sum() / (1 + y / self.freq))

    def convexity(self, y):
        t, cf = self.cash_flows()
        pv = cf * self._discount(t, y)
        return float((t * (t + 1 / self.freq)) @ pv / pv.sum() / (1 + y / self.freq) ** 2)

    def curve_price(self, curve, spread=0.0):
        t, cf = self.cash_flows()
        return float(cf @ np.exp(-(curve.rate(t) + spread) * t))

    def key_rate_durations(self, curve, key_tenors, spread=0.0):
        t, cf = self.cash_flows()
        pv = cf * np.exp(-(curve.rate(t) + spread) * t)
        return hat_weights(t, key_tenors).T @ (t * pv) / pv.sum()

    def _discount(self, t, y):
        if y <= -self.freq:
            raise ValueError("yield is too negative to discount")
        return (1 + y / self.freq) ** (-self.freq * t)


def hat_weights(times, key_tenors):
    eye = np.eye(len(key_tenors))
    return np.column_stack([np.interp(times, key_tenors, row) for row in eye])
