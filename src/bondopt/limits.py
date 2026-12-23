# Portfolio limits, compiled into labelled linear constraints.

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sp

PERCENT_COLUMNS = {"yield", "coupon", "spread"}


@dataclass(frozen=True)
class GroupLimit:
    column: str
    group: str | None = None
    low: float = -np.inf
    high: float = np.inf
    relative: bool = False


@dataclass(frozen=True)
class ExposureLimit:
    column: str
    low: float = -np.inf
    high: float = np.inf
    relative: bool = False


@dataclass(frozen=True)
class PositionLimit:
    high: float


@dataclass(frozen=True)
class Eligibility:
    column: str
    low: float


@dataclass(frozen=True)
class CompiledLimits:
    limits: list
    labels: list[str]
    owner: np.ndarray
    A: sp.csr_array
    low: np.ndarray
    high: np.ndarray
    max_position: np.ndarray
    allowed_by: dict[int, np.ndarray]
    eligible: np.ndarray

    @cached_property
    def size(self):
        if not self.A.shape[0]:
            return np.ones(0)
        return np.maximum(abs(self.A).max(axis=1).toarray().ravel(), 1e-12)

    def ceiling(self, current=None):
        held = np.zeros(len(self.eligible)) if current is None else np.asarray(current, dtype=float)
        return np.where(self.eligible, self.max_position, np.minimum(self.max_position, held))

    def breaches(self, weights, tol=1e-6, current=None, cash=0.0):
        w = np.asarray(weights, dtype=float)
        value = self.A @ w
        over = np.maximum(self.low - value, value - self.high)
        out = {self.labels[i]: float(over[i]) for i in np.flatnonzero(over > tol * self.size)}
        for name, excess in (
            ("position limit", (w - self.max_position).max()),
            ("eligibility", (w - self.ceiling(current))[~self.eligible].max(initial=0.0)),
            ("no short positions", -w.min()),
            ("fully invested", abs(w.sum() + cash - 1)),
        ):
            if excess > tol:
                out[name] = float(excess)
        return out


def column_name(column):
    if column.startswith("krd_"):
        return f"{column.removeprefix('krd_').removesuffix('y')}-year rate sensitivity"
    return column


def describe(limit):
    if isinstance(limit, PositionLimit):
        return f"no bond above {_percent(limit.high)}"
    if isinstance(limit, Eligibility):
        return f"buy only bonds with {limit.column} of at least {limit.low:g}"
    weight = isinstance(limit, GroupLimit)
    if weight:
        show = _percent
        subject = f"each {limit.column}" if limit.group is None else f"{limit.column} {limit.group}"
    else:
        show = _percent if limit.column in PERCENT_COLUMNS else "{:.4g}".format
        subject = column_name(limit.column)
    if limit.relative and limit.low == -limit.high:
        return f"{subject} within {show(limit.high)} of the benchmark"
    bounds = []
    if limit.low > -np.inf:
        bounds.append(f"at least {show(limit.low)}")
    if limit.high < np.inf:
        bounds.append(f"at most {show(limit.high)}")
    return f"{subject} {' and '.join(bounds)}" + (" relative to the benchmark" if limit.relative else "")


def _percent(weight):
    return f"{weight * 100:.4g}%"


def compile_limits(limits, df, benchmark):
    limits = list(limits)
    b = None if benchmark is None else benchmark.reindex(df.index).to_numpy()
    labels, owner, rows, low, high = [], [], [], [], []
    max_position = np.ones(len(df))
    allowed_by = {}

    def add(label, row, limit):
        if limit.low > limit.high:
            raise ValueError(f"{label}: the minimum {limit.low} is above the maximum {limit.high}")
        if limit.relative and b is None:
            raise ValueError(f"{label}: there is no benchmark to compare with")
        shift = row @ b if limit.relative else 0.0
        owner.append(number)
        labels.append(label + (" vs benchmark" if limit.relative else ""))
        rows.append(row)
        low.append(limit.low + shift)
        high.append(limit.high + shift)

    for number, limit in enumerate(limits):
        if isinstance(limit, PositionLimit):
            max_position = np.minimum(max_position, limit.high)
            continue
        if limit.column not in df.columns:
            raise ValueError(f"unknown column '{limit.column}'")
        values = df[limit.column]
        if isinstance(limit, Eligibility):
            allowed_by[number] = (values >= limit.low).to_numpy()
        elif isinstance(limit, ExposureLimit):
            add(column_name(limit.column), values.to_numpy(dtype=float), limit)
        elif isinstance(limit, GroupLimit):
            groups = sorted(values.unique())
            if limit.group is not None and limit.group not in groups:
                raise ValueError(f"no bonds have {limit.column} '{limit.group}'")
            for group in groups if limit.group is None else [limit.group]:
                add(f"{limit.column} {group}", (values == group).to_numpy(dtype=float), limit)
        else:
            raise TypeError(f"not a limit: {limit!r}")

    A = sp.csr_array(np.array(rows)) if rows else sp.csr_array((0, len(df)))
    return CompiledLimits(
        limits, labels, np.array(owner, dtype=int), A, np.array(low), np.array(high), max_position,
        allowed_by, np.logical_and.reduce(list(allowed_by.values()) or [np.ones(len(df), dtype=bool)]))


def limit_report(compiled, weights):
    value = compiled.A @ np.asarray(weights)
    return pd.DataFrame({
        "limit": compiled.labels, "value": value, "low": compiled.low, "high": compiled.high,
        "room": np.minimum(value - compiled.low, compiled.high - value),
    })
