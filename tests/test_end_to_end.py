# Runs the whole library from YAML files to traded portfolios.

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from bondopt.bonds import Bond, ZeroCurve
from bondopt.guidelines import load_guidelines, parse_guidelines
from bondopt.optimizer import InfeasibleError, optimize
from bondopt.rebalance import Market, Rebalancer, load_events
from bondopt.risk import build_risk_model
from bondopt.trading import Account
from bondopt.universe import CURVE, generate_universe, market_value_benchmark

ROOT = Path(__file__).parents[1]
CORE = ROOT / "guidelines" / "core_muni.yaml"
PENSION = ROOT / "guidelines" / "pension.yaml"


def build(seed):
    df = generate_universe(seed=seed)
    benchmark = market_value_benchmark(df)
    risk = build_risk_model(df)
    return df, benchmark, risk, optimize(df, benchmark, risk, load_guidelines(CORE).to_limits(df))


@pytest.fixture(scope="module")
def built():
    return build(0)


@pytest.mark.parametrize("seed", range(5))
def test_yaml_rules_hold_on_different_universes(seed):
    df, benchmark, _, result = build(seed)
    w, tol = result.weights, 1e-5
    weight_in = lambda column: w.groupby(df[column]).sum()
    assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= 0.02 + tol
    assert abs(w @ df["duration"] - benchmark @ df["duration"]) <= 0.25 + tol
    assert weight_in("issuer").max() <= 0.02 + tol
    assert weight_in("state").max() <= 0.15 + tol and weight_in("state")["IL"] <= 0.05 + tol
    assert weight_in("rating")["BBB"] <= 0.05 + tol
    assert weight_in("sector")["Healthcare"] <= 0.10 + tol
    assert w[df["amount_musd"] < 20].sum() == 0
    assert result.tracking_error < 0.01


def test_same_inputs_same_portfolio(built):
    pd.testing.assert_series_equal(built[3].weights, build(0)[3].weights)


def test_portfolio_follows_the_benchmark_when_rates_move(built):
    df, benchmark, _, result = built
    shifts = {"up 1%": lambda t: 0.01, "down 1%": lambda t: -0.01, "steeper": lambda t: 0.01 * (t - 10) / 20}
    for name, shift in shifts.items():
        moved = ZeroCurve(CURVE.tenors, tuple(r + shift(t) for t, r in zip(CURVE.tenors, CURVE.rates)))
        after = pd.Series(
            [Bond(c, m).curve_price(moved, s) for c, m, s in zip(df["coupon"], df["maturity"], df["spread"])],
            index=df.index,
        )
        returns = after / df["dirty_price"] - 1
        assert abs(benchmark @ returns) > 0.005, name
        assert abs(result.weights @ returns - benchmark @ returns) < 0.0025, name


def test_impossible_yaml_is_infeasible(built):
    df, benchmark, risk, _ = built
    rules = parse_guidelines("name: T\nrating: {groups: {AAA: {min: 60%}, AA: {min: 60%}}}")
    with pytest.raises(InfeasibleError):
        optimize(df, benchmark, risk, rules.to_limits(df))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_year_of_events_from_files(seed, tmp_path):
    df = generate_universe(seed=seed)
    engine = Rebalancer(Market(df), Account.from_cash(df, 500), load_guidelines(CORE), tmp_path / "log.jsonl")
    engine.handle()
    issuer = engine.account.weights(df)[df["rating"] == "AA"].groupby(df["issuer"]).sum().idxmax()
    for event in load_events(ROOT / "examples" / "events.yaml"):
        if event.kind == "rating_change":
            event = event.model_copy(update={"issuer": issuer})
        engine.handle(event)
    assert [r.status for r in engine.records] == ["traded"] * 5
    for record in engine.records:
        assert record.after.broken_limits == []
        assert record.after.tracking_error_bp < 30
        assert abs(record.after.duration - record.after.target_duration) <= 0.26
        assert record.after.cash_musd >= 0
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 5


@pytest.mark.parametrize("seed", [1, 2])
def test_pension_file_on_other_universes(seed):
    df = generate_universe(seed=seed)
    engine = Rebalancer(Market(df), Account.from_cash(df, 280), load_guidelines(PENSION))
    record = engine.handle()
    assert record.status == "traded" and record.after.broken_limits == []


def run_example(name, *args, cwd):
    return subprocess.run([sys.executable, str(ROOT / "examples" / name), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd)


@pytest.mark.parametrize("name, args, expected", [
    ("build_portfolio.py", [], ["Tracking error", "What is holding it back", "Rate rises, Jan-Oct 2022"]),
    ("find_conflicts.py", [], ["cannot all be met together", "state CA at least 20%", "rating AAA at least 60%"]),
    ("find_conflicts.py", [CORE], ["can all be met"]),
    ("rebalance_events.py", [], ["build: traded", "rating change: traded", "Broken limits"]),
    ("match_pension.py", [], ["needed", "surplus_musd"]),
])
def test_examples_run(name, args, expected, tmp_path):
    result = run_example(name, *args, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    for text in expected:
        assert text in result.stdout


def test_examples_explain_mistakes_without_a_traceback(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: T\nposition: {max: 5}")
    for name, args, message in [
        ("build_portfolio.py", [bad], "bad.yaml: position > max"),
        ("build_portfolio.py", [CORE, 20], "smaller minimum position"),
        ("build_portfolio.py", [tmp_path / "missing.yaml"], "missing.yaml"),
        ("rebalance_events.py", [bad], "bad.yaml"),
    ]:
        failed = run_example(name, *args, cwd=tmp_path)
        assert failed.returncode == 1 and message in failed.stderr, failed.stderr
        assert "Traceback" not in failed.stderr
