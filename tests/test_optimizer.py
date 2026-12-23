# Checks that optimized portfolios keep every limit and cannot be improved.

import cvxpy as cp
import numpy as np
import pytest

from bondopt.limits import Eligibility, ExposureLimit, GroupLimit, PositionLimit, compile_limits
from bondopt.optimizer import InfeasibleError, optimize

LIMITS = [
    ExposureLimit("duration", -0.25, 0.25, relative=True),
    GroupLimit("sector", low=-0.05, high=0.05, relative=True),
    GroupLimit("issuer", high=0.02),
    GroupLimit("state", high=0.15),
    GroupLimit("rating", "BBB", high=0.05),
    PositionLimit(0.02),
    Eligibility("amount_musd", 20),
]
SMALL_LIMITS = [
    ExposureLimit("duration", -0.5, 0.5, relative=True),
    GroupLimit("issuer", high=0.12),
    GroupLimit("rating", "BBB", high=0.03),
    PositionLimit(0.08),
]


@pytest.fixture(scope="module")
def full(universe, benchmark, risk):
    return optimize(universe, benchmark, risk, LIMITS)


def test_full_size_portfolio_keeps_every_limit(universe, benchmark, full):
    w, tol = full.weights, 1e-5
    assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= 0.02 + tol
    assert abs(w @ universe["duration"] - benchmark @ universe["duration"]) <= 0.25 + tol
    gap = w.groupby(universe["sector"]).sum() - benchmark.groupby(universe["sector"]).sum()
    assert gap.abs().max() <= 0.05 + tol
    assert w.groupby(universe["issuer"]).sum().max() <= 0.02 + tol
    assert w.groupby(universe["state"]).sum().max() <= 0.15 + tol
    assert w[universe["rating"] == "BBB"].sum() <= 0.05 + tol
    assert w[universe["amount_musd"] < 20].sum() == 0


def test_full_size_solve_is_quick(full):
    assert full.solve_seconds < 30


def test_benchmark_breaks_the_limits_but_portfolio_tracks_it(universe, benchmark, risk, full):
    assert compile_limits(LIMITS, universe, benchmark).breaches(benchmark)
    assert 0 < full.tracking_error < 0.01


def test_without_limits_the_answer_is_the_benchmark(small):
    df, benchmark, risk = small
    result = optimize(df, benchmark, risk)
    assert result.tracking_error < 1e-5
    assert np.allclose(result.weights, benchmark, atol=1e-3)


def test_a_different_solver_agrees(small):
    df, benchmark, risk = small
    ours = optimize(df, benchmark, risk, SMALL_LIMITS)
    other = optimize(df, benchmark, risk, SMALL_LIMITS, solver=cp.CLARABEL)
    assert ours.tracking_error == pytest.approx(other.tracking_error, rel=1e-3)


def test_no_allowed_portfolio_does_better(small):
    df, benchmark, risk = small
    best = optimize(df, benchmark, risk, SMALL_LIMITS)
    rng = np.random.default_rng(0)
    b = benchmark.to_numpy()
    compared = 0
    for _ in range(40):
        skew = benchmark * rng.uniform(0.2, 5, len(df))
        other = optimize(df, skew / skew.sum(), risk, [
            limit for limit in SMALL_LIMITS if not getattr(limit, "relative", False)
        ]).weights
        if best.limits.breaches(other):
            continue
        compared += 1
        for step in (0.01, 0.1, 1.0):
            mixed = (1 - step) * best.weights + step * other
            assert risk.tracking_error(mixed - b) >= best.tracking_error * (1 - 1e-4)
    assert compared >= 5


def test_tighter_limits_never_track_better(small):
    df, benchmark, risk = small
    errors = [
        optimize(df, benchmark, risk, [GroupLimit("rating", "AA", high=cap)]).tracking_error
        for cap in (0.4, 0.3, 0.2, 0.1)
    ]
    assert benchmark[df["rating"] == "AA"].sum() > 0.4
    assert all(tighter > 1.05 * looser for looser, tighter in zip(errors, errors[1:]))


def test_clashing_limits_are_reported_as_infeasible(small):
    df, benchmark, risk = small
    with pytest.raises(InfeasibleError):
        optimize(df, benchmark, risk, [GroupLimit("rating", high=0.2)])
    with pytest.raises(InfeasibleError):
        optimize(df, benchmark, risk, [PositionLimit(0.005)])
    with pytest.raises(InfeasibleError, match="eligible"):
        optimize(df, benchmark, risk, [Eligibility("amount_musd", 1e9)])


def test_minimums_work_too(small):
    df, benchmark, risk = small
    result = optimize(df, benchmark, risk, [GroupLimit("rating", "AAA", low=0.6)])
    assert result.weights[df["rating"] == "AAA"].sum() == pytest.approx(0.6, abs=1e-4)


def test_report_shows_the_binding_limit(small):
    df, benchmark, risk = small
    result = optimize(df, benchmark, risk, [GroupLimit("rating", "BBB", high=0.01), GroupLimit("rating", "AA", high=0.99)])
    room = result.report().set_index("limit")["room"]
    assert room["rating BBB"] == pytest.approx(0, abs=1e-5)
    assert room["rating AA"] > 0.1


@pytest.mark.parametrize("limit, message", [
    (GroupLimit("planet", high=0.1), "unknown column"),
    (GroupLimit("state", "ZZ", high=0.1), "no bonds have state 'ZZ'"),
    (GroupLimit("state", "CA", low=0.2, high=0.1), "above the maximum"),
])
def test_mistakes_get_clear_errors(small, limit, message):
    df, benchmark, risk = small
    with pytest.raises(ValueError, match=message):
        optimize(df, benchmark, risk, [limit])


def test_bad_benchmark_is_rejected(small):
    df, benchmark, risk = small
    with pytest.raises(ValueError, match="benchmark"):
        optimize(df, benchmark.iloc[1:], risk)
    with pytest.raises(ValueError, match="benchmark"):
        optimize(df, benchmark * 2, risk)


@pytest.mark.parametrize("floor", [0.040, 0.0446, 0.047])
def test_limits_on_small_numbers_are_not_mistaken_for_impossible(small, floor):
    df, benchmark, risk = small
    limit = [ExposureLimit("yield", low=floor)]
    ours = optimize(df, benchmark, risk, limit)
    other = optimize(df, benchmark, risk, limit, solver=cp.CLARABEL)
    assert ours.weights @ df["yield"] >= floor - 1e-6
    assert ours.tracking_error == pytest.approx(other.tracking_error, rel=1e-3)
    with pytest.raises(InfeasibleError):
        optimize(df, benchmark, risk, [ExposureLimit("yield", low=df["yield"].max() + 1e-4)])


def test_a_stalled_solver_is_replaced(small):
    df, benchmark, risk = small
    stalled = optimize(df, benchmark, risk, SMALL_LIMITS, max_iter=1)
    assert stalled.tracking_error == pytest.approx(optimize(df, benchmark, risk, SMALL_LIMITS).tracking_error, rel=1e-3)
