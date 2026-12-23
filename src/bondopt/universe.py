# Generates a synthetic universe of US municipal bonds and its benchmark.

import numpy as np
import pandas as pd

from .bonds import Bond, ZeroCurve

RATINGS = ("AAA", "AA", "A", "BBB")
KEY_TENORS = (1, 2, 5, 10, 20, 30)
KRD_COLUMNS = tuple(f"krd_{k}y" for k in KEY_TENORS)

CURVE = ZeroCurve((1, 2, 5, 10, 20, 30), (0.0250, 0.0252, 0.0265, 0.0310, 0.0385, 0.0415))

RATING_MIX = {"AAA": 0.15, "AA": 0.50, "A": 0.25, "BBB": 0.10}
RATING_SPREAD = {"AAA": 0.0005, "AA": 0.0025, "A": 0.0060, "BBB": 0.0125}

SECTOR_MIX = {
    "General obligation": 0.30, "Transportation": 0.16, "Utilities": 0.14, "Healthcare": 0.12,
    "Education": 0.10, "Special tax": 0.10, "Housing": 0.08,
}
SECTOR_SPREAD = {
    "General obligation": 0.0, "Transportation": 0.0010, "Utilities": 0.0005, "Healthcare": 0.0025,
    "Education": 0.0010, "Special tax": 0.0008, "Housing": 0.0015,
}
STATE_MIX = {
    "CA": 0.18, "NY": 0.16, "TX": 0.12, "FL": 0.06, "IL": 0.06, "PA": 0.05, "NJ": 0.05, "MA": 0.05,
    "WA": 0.05, "OH": 0.04, "GA": 0.04, "CO": 0.04, "MI": 0.04, "NC": 0.03, "VA": 0.03,
}


def generate_universe(n_bonds=2000, n_issuers=300, seed=0):
    if not 1 <= n_issuers <= n_bonds:
        raise ValueError("need at least one issuer, and at least one bond per issuer")
    rng = np.random.default_rng(seed)

    issuers = pd.DataFrame({
        "issuer": [f"ISS{i:04d}" for i in range(n_issuers)],
        "state": _draw(rng, STATE_MIX, n_issuers),
        "sector": _draw(rng, SECTOR_MIX, n_issuers),
        "rating": _draw(rng, RATING_MIX, n_issuers),
    })
    size = rng.lognormal(0, 0.8, n_issuers)
    extra = rng.choice(n_issuers, n_bonds - n_issuers, p=size / size.sum())
    owner = np.sort(np.concatenate([np.arange(n_issuers), extra]))
    df = issuers.iloc[owner].reset_index(drop=True)
    df.index = pd.Index([f"BOND{i:05d}" for i in range(n_bonds)], name="bond_id")

    df["maturity"] = np.round(1 + 29 * rng.beta(1.3, 1.7, n_bonds), 2)
    df["coupon"] = rng.choice([0.03, 0.04, 0.05], n_bonds, p=[0.15, 0.25, 0.60])
    df["amount_musd"] = np.round(np.clip(rng.lognormal(3.0, 0.9, n_bonds), 2, 500), 1)
    noise = rng.normal(0, 0.0008, n_bonds)
    fair = df["rating"].map(RATING_SPREAD) + df["sector"].map(SECTOR_SPREAD)
    df["spread"] = np.maximum(fair + noise, 0.0)

    return price_universe(df)


def price_universe(df, curve=CURVE):
    rows = []
    for coupon, maturity, spread in zip(df["coupon"], df["maturity"], df["spread"]):
        bond = Bond(coupon, maturity)
        dirty = bond.curve_price(curve, spread)
        clean = dirty - bond.accrued
        y = bond.yield_from_price(clean)
        krd = bond.key_rate_durations(curve, KEY_TENORS, spread)
        rows.append((clean, dirty, y, krd.sum(), bond.convexity(y), *krd))
    columns = ["clean_price", "dirty_price", "yield", "duration", "convexity", *KRD_COLUMNS]
    return df.drop(columns=columns, errors="ignore").join(
        pd.DataFrame(rows, index=df.index, columns=columns)
    )


def market_value_benchmark(df):
    value = df["amount_musd"] * df["dirty_price"]
    return (value / value.sum()).rename("benchmark")


def _draw(rng, mix, n):
    p = np.array(list(mix.values()))
    p = p / p.sum()
    counts = np.floor(p * n).astype(int)
    leftover = np.argsort(counts - p * n, kind="stable")[: n - counts.sum()]
    counts[leftover] += 1
    return rng.permutation(np.repeat(np.array(list(mix), dtype=object), counts))
