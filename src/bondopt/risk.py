# Factor risk model: how bond returns move together, and how far a portfolio is from its target.

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .universe import KEY_TENORS, KRD_COLUMNS, RATINGS

BLOCKS = ("rates", "rating", "sector", "state", "issuer")


@dataclass(frozen=True)
class RiskConfig:
    rate_vol: float = 0.0090
    rate_corr_decay: float = 0.35
    rating_vol: dict = field(default_factory=lambda: {"AAA": 0.0010, "AA": 0.0015, "A": 0.0025, "BBB": 0.0045})
    rating_corr: float = 0.7
    sector_vol: float = 0.0010
    state_vol: float = 0.0008
    issuer_vol: dict = field(default_factory=lambda: {"AAA": 0.0008, "AA": 0.0012, "A": 0.0022, "BBB": 0.0045})
    specific_vol: float = 0.0008


@dataclass(frozen=True)
class RiskModel:
    loadings: sp.csr_array
    specific: np.ndarray
    blocks: dict[str, slice]
    rate_root: np.ndarray

    def tracking_error(self, active):
        return float(np.sqrt(sum(self.variance_by_block(active).values())))

    def distance(self, weights, target):
        w = np.asarray(weights, dtype=float)
        exposure = self.loadings.T @ w - target.exposure
        own = self.specific * (w - target.weights)
        return float(np.sqrt(exposure @ exposure + own @ own))

    def variance_by_block(self, active):
        a = np.asarray(active, dtype=float)
        exposure = self.loadings.T @ a
        out = {name: float(exposure[s] @ exposure[s]) for name, s in self.blocks.items()}
        out["specific"] = float(np.sum((self.specific * a) ** 2))
        return out

    def covariance(self):
        return (self.loadings @ self.loadings.T).toarray() + np.diag(self.specific**2)


@dataclass(frozen=True)
class Target:
    exposure: np.ndarray
    weights: np.ndarray
    benchmark: pd.Series | None = None


def benchmark_target(df, benchmark, risk):
    b = benchmark.reindex(df.index).to_numpy(dtype=float)
    if len(benchmark) != len(df) or np.isnan(b).any() or abs(b.sum() - 1) > 1e-6:
        raise ValueError("the benchmark must cover every bond and sum to 1")
    return Target(risk.loadings.T @ b, b, benchmark)


def build_risk_model(df, config=RiskConfig()):
    duration = df["duration"].to_numpy()

    logs = np.log(np.array(KEY_TENORS, dtype=float))
    rate_corr = np.exp(-config.rate_corr_decay * np.abs(logs[:, None] - logs[None, :]))
    rate_root = np.linalg.cholesky(config.rate_vol**2 * rate_corr)
    rates = -df[list(KRD_COLUMNS)].to_numpy() @ rate_root

    vol = np.array([config.rating_vol[r] for r in RATINGS])
    corr = np.full((len(RATINGS),) * 2, config.rating_corr)
    np.fill_diagonal(corr, 1.0)
    if not df["rating"].isin(RATINGS).all():
        raise ValueError(f"unknown rating: use one of {', '.join(RATINGS)}")
    rating_index = df["rating"].map({r: i for i, r in enumerate(RATINGS)}).to_numpy(dtype=int)
    rating = -duration[:, None] * np.linalg.cholesky(corr * np.outer(vol, vol))[rating_index]

    issuer_vol = df["rating"].map(config.issuer_vol).to_numpy()
    parts = {
        "rates": sp.csr_array(rates),
        "rating": sp.csr_array(rating),
        "sector": _one_hot(df["sector"], -duration * config.sector_vol),
        "state": _one_hot(df["state"], -duration * config.state_vol),
        "issuer": _one_hot(df["issuer"], -duration * issuer_vol),
    }
    blocks, start = {}, 0
    for name in BLOCKS:
        blocks[name] = slice(start, start + parts[name].shape[1])
        start = blocks[name].stop
    loadings = sp.csr_array(sp.hstack([parts[b] for b in BLOCKS]))
    return RiskModel(loadings, duration * config.specific_vol, blocks, rate_root)


def _one_hot(labels, values):
    codes, names = pd.factorize(labels, sort=True)
    return sp.csr_array((values, (np.arange(len(codes)), codes)), shape=(len(codes), len(names)))
