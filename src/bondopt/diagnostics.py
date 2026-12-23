# Explains which limits clash and what the binding ones cost.

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from .limits import PERCENT_COLUMNS, Eligibility, ExposureLimit, PositionLimit, compile_limits, describe

TOLERANCE = 1e-7


@dataclass(frozen=True)
class Diagnosis:
    conflicts: list[list[str]]
    fixes: list[str]

    @property
    def feasible(self):
        return not self.conflicts

    def __str__(self):
        if self.feasible:
            return "These rules can all be met."
        lines = []
        for rules in self.conflicts:
            alone = len(rules) == 1
            lines.append("This rule cannot be met:" if alone else "These rules cannot all be met together:")
            lines += [f"  - {rule}" for rule in rules]
        return "\n".join([*lines, "The smallest change that would work:", *(f"  - {fix}" for fix in self.fixes)])


def diagnose(df, limits, benchmark=None, invested=1.0):
    limits = list(limits)
    compiled = compile_limits(limits, df, benchmark)
    bend, fixes = _bend(compiled, range(len(limits)), invested)
    conflicts, remaining = [], set(range(len(limits)))
    while bend:
        suspects = [i for i in sorted(bend) if i in remaining]
        if not suspects or not _bend(compiled, suspects, invested)[0]:
            suspects = sorted(remaining)
        for i in list(suspects):
            others = [j for j in suspects if j != i]
            if _bend(compiled, others, invested)[0]:
                suspects = others
        conflicts.append([describe(limits[i]) for i in suspects])
        remaining -= set(suspects)
        bend, _ = _bend(compiled, sorted(remaining), invested)
    return Diagnosis(conflicts, fixes)


def _bend(compiled, active, invested):
    w = cp.Variable(len(compiled.max_position), nonneg=True)
    tests, penalty = [], 0

    def soften(i, left, right, rows, sign, size=()):
        nonlocal penalty
        exposure = isinstance(compiled.limits[i], ExposureLimit)
        unit = (float(np.std(compiled.A[rows].toarray())) if exposure else 0) or 1.0
        slack = cp.Variable(size, nonneg=True)
        penalty += cp.sum(slack)
        tests.append((i, left / unit <= right / unit + slack, slack, rows, sign, unit))

    for i in active:
        limit = compiled.limits[i]
        if isinstance(limit, PositionLimit):
            soften(i, w, limit.high, None, 1)
        elif isinstance(limit, Eligibility):
            barred = np.flatnonzero(~compiled.allowed_by[i])
            if len(barred):
                soften(i, cp.sum(w[barred]), 0, None, 1)
        else:
            rows = np.flatnonzero(compiled.owner == i)
            for side, sign in ((compiled.high, 1), (compiled.low, -1)):
                use = rows[np.isfinite(side[rows])]
                if len(use):
                    soften(i, sign * (compiled.A[use] @ w), sign * side[use], use, sign, len(use))

    if not tests:
        return set(), []
    problem = cp.Problem(
        cp.Minimize(penalty), [cp.sum(w) == invested, *(rule for _, rule, *_ in tests)])
    problem.solve(solver=cp.HIGHS)
    if problem.status != "optimal":
        raise RuntimeError(f"the diagnosis did not finish: {problem.status}")
    if problem.value <= TOLERANCE:
        return set(), []

    involved, fixes = set(), []
    for i, rule, slack, rows, sign, unit in tests:
        if np.max(np.abs(rule.dual_value)) > TOLERANCE:
            involved.add(i)
        for k in np.flatnonzero(np.atleast_1d(slack.value) > 1e-6):
            fixes.append(_fix(compiled, i, rows, k, sign, unit * float(np.atleast_1d(slack.value)[k])))
    return involved, fixes


def _fix(compiled, i, rows, k, sign, amount):
    limit = compiled.limits[i]
    if isinstance(limit, PositionLimit):
        return f"allow up to {_up(limit.high + amount)} in one bond (now {limit.high * 100:.4g}%)"
    if isinstance(limit, Eligibility):
        return f"allow {_up(amount)} of the portfolio in bonds with {limit.column} below {limit.low:g}"
    row = rows[k]
    label = compiled.labels[row].removesuffix(" vs benchmark")
    verb, word, old = ("raise", "maximum", compiled.high[row]) if sign > 0 else ("lower", "minimum", compiled.low[row])
    if isinstance(limit, ExposureLimit):
        if limit.column in PERCENT_COLUMNS:
            return f"{verb} the {word} {label} by {_up(amount)[:-1]} percentage points (now {old * 100:.4g}%)"
        return f"{verb} the {word} {label} by {np.ceil(amount * 1000) / 1000:g} (now {old:.4g})"
    new = _up(old + amount) if sign > 0 else f"{np.floor((old - amount) * 1e4 + 1e-6) / 100:g}%"
    return f"{verb} the {word} for {label} to {new} (now {old * 100:.4g}%)"


def _up(weight):
    return f"{np.ceil(weight * 1e4 - 1e-6) / 100:g}%"


def explain_binding(portfolio, top=10):
    compiled, te = portfolio.limits, portfolio.tracking_error * 1e4
    if te < 0.01:
        return ["Nothing is holding the portfolio back: it already matches its target."]
    found = []
    for prices, bounds, verb, word in (
        (portfolio.high_price, compiled.high, "Raising", "maximum"),
        (portfolio.low_price, compiled.low, "Lowering", "minimum"),
    ):
        for row in np.flatnonzero(prices > 0):
            limit = compiled.limits[compiled.owner[row]]
            percent = not isinstance(limit, ExposureLimit) or limit.column in PERCENT_COLUMNS
            if not isinstance(limit, ExposureLimit):
                step, by = 0.01, "1 percentage point"
            else:
                step, by = (0.001, "0.1 percentage points") if percent else (0.1, "0.1")
            gain = prices[row] * step / (2 * te)
            label = compiled.labels[row].removesuffix(" vs benchmark")
            now = f"{bounds[row] * 100:.4g}%" if percent else f"{bounds[row]:.2f}"
            found.append((gain, f"{verb} the {word} for {label} (now {now}) by {by} "
                                f"would cut tracking error by about {gain:.2f} bp."))
    capped = compiled.eligible & (portfolio.weights.to_numpy() >= compiled.max_position - 1e-6)
    price = portfolio.ceiling_price[capped].sum()
    if price > 0:
        gain = price * 0.001 / (2 * te)
        found.append((gain, f"Raising the most allowed in one bond by 0.1 percentage points "
                            f"would cut tracking error by about {gain:.2f} bp."))
    found = sorted((f for f in found if f[0] >= 0.005), key=lambda f: -f[0])
    return [text for _, text in found[:top]] or ["No limit is costing a noticeable amount of tracking error."]
