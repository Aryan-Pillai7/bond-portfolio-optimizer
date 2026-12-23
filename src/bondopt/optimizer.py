# Finds the portfolio closest to its target within every limit, using OSQP.

import time
import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

from .limits import CompiledLimits, compile_limits, limit_report
from .risk import Target, benchmark_target

BP = 1e4
DUST = 1e-7


class InfeasibleError(Exception):
    pass


@dataclass(frozen=True)
class Portfolio:
    weights: pd.Series
    tracking_error: float
    limits: CompiledLimits
    solve_seconds: float
    low_price: np.ndarray
    high_price: np.ndarray
    ceiling_price: np.ndarray

    @property
    def holdings(self):
        return self.weights[self.weights > 0].sort_values(ascending=False)

    def report(self):
        return limit_report(self.limits, self.weights)


@dataclass(frozen=True)
class TradeTerms:
    current: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray
    aversion: float


def optimize(df, target, risk, limits=(), solver=cp.OSQP, **solver_options):
    if not isinstance(target, Target):
        target = benchmark_target(df, target, risk)
    compiled = compile_limits(limits, df, target.benchmark)
    portfolio = solve(df, target, risk, compiled, np.zeros(len(df)), compiled.ceiling(),
                      solver=solver, **solver_options)
    breaches = compiled.breaches(portfolio.weights, tol=1e-5)
    if breaches:
        raise RuntimeError(f"the solution breaks limits: {breaches}")
    return portfolio


def solve(df, target, risk, compiled, floor, ceiling, invested=(1.0, 1.0), terms=None,
          solver=cp.OSQP, **solver_options):
    keep = np.flatnonzero(ceiling > 0)
    n = len(keep)
    if not n:
        raise InfeasibleError("no bond is eligible")
    if (floor[keep] > ceiling[keep] + 1e-12).any():
        raise InfeasibleError("a bond must be held above its limit")

    if not possible(compiled, keep, floor, ceiling, invested):
        raise InfeasibleError("no portfolio satisfies all the limits at once")

    x = cp.Variable(n)
    w = x / n
    exposure = cp.Variable(len(target.exposure))
    at_most = x <= n * ceiling[keep]
    constraints = [
        x >= n * floor[keep],
        at_most,
        exposure == BP * (risk.loadings[keep].T @ w - target.exposure),
    ]
    if invested[0] == invested[1]:
        constraints.append(cp.sum(x) == n * invested[0])
    else:
        constraints += [cp.sum(x) >= n * invested[0], cp.sum(x) <= n * invested[1]]

    A = compiled.A[:, keep]
    high = np.flatnonzero(np.isfinite(compiled.high))
    low = np.flatnonzero(np.isfinite(compiled.low))
    size = compiled.size
    scaled = sp.diags_array(1 / size) @ A if len(size) else A
    below = scaled[high] @ w <= compiled.high[high] / size[high] if len(high) else None
    above = -(scaled[low] @ w) <= -compiled.low[low] / size[low] if len(low) else None
    constraints += [c for c in (below, above) if c is not None]

    objective = cp.sum_squares(exposure) + cp.sum_squares(
        cp.multiply(BP * risk.specific[keep], w - target.weights[keep]))
    if terms is not None:
        change = x - n * terms.current[keep]
        moved = cp.Variable(n)
        constraints += [moved >= change, moved >= -change]
        cost = terms.linear[keep] / n @ moved + cp.sum_squares(
            cp.multiply(np.sqrt(terms.quadratic[keep]) / n, change))
        objective += terms.aversion * BP * cost

    problem = cp.Problem(cp.Minimize(objective), constraints)
    if solver == cp.OSQP:
        solver_options = {"eps_abs": 1e-6, "eps_rel": 1e-6, "max_iter": 200_000, "polishing": True,
                          "eps_prim_inf": 1e-7} | solver_options
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        problem.solve(solver=solver, **solver_options)
    if solver == cp.OSQP and problem.status != "optimal":
        problem.solve(solver=cp.CLARABEL)
    seconds = time.perf_counter() - start
    if problem.status in ("infeasible", "infeasible_inaccurate"):
        raise InfeasibleError("no portfolio satisfies all the limits at once")
    if problem.status != "optimal":
        raise RuntimeError(f"the solver stopped without an answer: {problem.status}")

    weights = np.zeros(len(df))
    weights[keep] = np.where(x.value / n > DUST, x.value / n, 0.0)
    if invested[0] == invested[1]:
        weights *= invested[0] / weights.sum()

    def prices(constraint, rows, count, scale):
        out = np.zeros(count)
        if constraint is not None:
            out[rows] = np.maximum(constraint.dual_value, 0) * scale
        return out

    return Portfolio(
        pd.Series(weights, index=df.index, name="weight"), risk.distance(weights, target), compiled, seconds,
        low_price=prices(above, low, len(compiled.low), 1 / size[low]),
        high_price=prices(below, high, len(compiled.high), 1 / size[high]),
        ceiling_price=prices(at_most, keep, len(df), n),
    )


def possible(compiled, keep, floor, ceiling, invested):
    A = compiled.A[:, keep]
    size = compiled.size
    high, low = np.isfinite(compiled.high), np.isfinite(compiled.low)
    ones = sp.csr_array(np.ones((1, len(keep))))
    scaled = sp.csr_array(sp.diags_array(1 / size) @ A) if len(size) else A
    left = sp.vstack([ones, -ones, scaled[np.flatnonzero(high)], -scaled[np.flatnonzero(low)]])
    right = np.concatenate([[invested[1], -invested[0]], (compiled.high / size)[high], -(compiled.low / size)[low]])
    answer = linprog(np.zeros(len(keep)), A_ub=left, b_ub=right,
                     bounds=np.column_stack([floor[keep], np.maximum(ceiling[keep], floor[keep])]), method="highs")
    return answer.status != 2
