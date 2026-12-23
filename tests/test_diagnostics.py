# Checks that conflicts are real and minimal, and that shadow prices are right.

import re

import numpy as np
import pytest

from bondopt.diagnostics import diagnose, explain_binding
from bondopt.limits import Eligibility, ExposureLimit, GroupLimit, PositionLimit, describe
from bondopt.optimizer import InfeasibleError, optimize
from test_optimizer import LIMITS

AAA = GroupLimit("rating", "AAA", low=0.6)
AA = GroupLimit("rating", "AA", low=0.6)
LONG = GroupLimit("sector", "Housing", high=0.05)


def possible(df, benchmark, risk, limits):
    try:
        optimize(df, benchmark, risk, limits)
        return True
    except InfeasibleError:
        return False


def test_names_exactly_the_two_rules_that_clash(universe, benchmark):
    result = diagnose(universe, [*LIMITS, AAA, AA], benchmark)
    assert result.conflicts == [["rating AAA at least 60%", "rating AA at least 60%"]]


def test_agrees_with_the_optimizer_on_random_rules(small):
    df, benchmark, risk = small
    rng = np.random.default_rng(4)
    clashes = 0
    for _ in range(40):
        pool = [
            PositionLimit(rng.uniform(0.013, 0.06)),
            ExposureLimit("duration", high=rng.uniform(2, 8)),
            ExposureLimit("yield", low=rng.uniform(0.03, 0.045)),
            GroupLimit("rating", "AAA", low=rng.uniform(0.1, 0.6)),
            GroupLimit("rating", "AA", low=rng.uniform(0.1, 0.6)),
            GroupLimit("state", high=rng.uniform(0.06, 0.2)),
            GroupLimit("sector", low=-0.05, high=0.05, relative=True),
            Eligibility("amount_musd", rng.uniform(5, 40)),
        ]
        limits = [pool[i] for i in rng.permutation(len(pool))[:5]]
        result = diagnose(df, limits, benchmark)
        assert result.feasible == possible(df, benchmark, risk, limits)
        if result.feasible:
            continue
        clashes += 1
        by_name = {describe(limit): limit for limit in limits}
        for names in result.conflicts:
            guilty = [by_name[name] for name in names]
            assert not possible(df, benchmark, risk, guilty)
            for left_out in guilty:
                assert possible(df, benchmark, risk, [g for g in guilty if g is not left_out])
    assert 10 <= clashes <= 35


def test_a_rule_that_is_impossible_alone(small):
    df, benchmark, _ = small
    result = diagnose(df, [LONG, GroupLimit("rating", high=0.2)], benchmark)
    assert result.conflicts == [["each rating at most 20%"]]
    assert "This rule cannot be met" in str(result)


def test_two_separate_conflicts_are_both_found(small):
    df, benchmark, _ = small
    result = diagnose(df, [AAA, AA, GroupLimit("sector", high=0.1), LONG], benchmark)
    assert sorted(result.conflicts) == [["each sector at most 10%"], ["rating AAA at least 60%", "rating AA at least 60%"]]


def test_eligibility_can_be_the_culprit(small):
    df, benchmark, _ = small
    result = diagnose(df, [Eligibility("amount_musd", 1e6), LONG], benchmark)
    assert result.conflicts == [["buy only bonds with amount_musd of at least 1e+06"]]


def test_possible_rules_get_a_clean_bill(universe, benchmark):
    result = diagnose(universe, LIMITS, benchmark)
    assert result.feasible and result.conflicts == [] and result.fixes == []
    assert str(result) == "These rules can all be met."


def test_following_the_advice_works(small):
    df, benchmark, risk = small
    fix = diagnose(df, [AAA, AA], benchmark).fixes
    assert len(fix) == 1
    group, new, old = re.fullmatch(r"lower the minimum for rating (\w+) to ([\d.]+)% \(now (\d+)%\)", fix[0]).groups()
    assert (float(new), old) == (40.0, "60")
    changed = {"AAA": 0.6, "AA": 0.6} | {group: float(new) / 100}
    assert possible(df, benchmark, risk, [GroupLimit("rating", g, low=v) for g, v in changed.items()])


def test_advice_on_yield_is_in_percentage_points(small):
    df, benchmark, risk = small
    limits = [ExposureLimit("yield", low=0.06), LONG]
    fix = diagnose(df, limits, benchmark).fixes[0]
    points = float(re.fullmatch(r"lower the minimum yield by ([\d.]+) percentage points \(now 6%\)", fix).group(1))
    assert possible(df, benchmark, risk, [ExposureLimit("yield", low=0.06 - points / 100 - 1e-6), LONG])
    assert 0.06 - points / 100 == pytest.approx(df["yield"].max(), abs=1.1e-4)


def test_shadow_prices_match_actually_loosening_the_limit(small):
    df, benchmark, risk = small
    cap = lambda x: [GroupLimit("rating", "AA", high=x), ExposureLimit("duration", high=0.5, relative=True)]
    before = optimize(df, benchmark, risk, cap(0.30), eps_abs=1e-8, eps_rel=1e-8)
    after = optimize(df, benchmark, risk, cap(0.301), eps_abs=1e-8, eps_rel=1e-8)
    real = (before.tracking_error - after.tracking_error) * 1e4 / 0.1
    text = explain_binding(before)[0]
    assert text.startswith("Raising the maximum for rating AA (now 30%) by 1 percentage point")
    assert float(re.search(r"about ([\d.]+) bp", text).group(1)) == pytest.approx(real, rel=0.05, abs=0.01)


def test_minimum_duration_and_position_limits_are_explained(small):
    df, benchmark, risk = small
    text = " ".join(explain_binding(optimize(df, benchmark, risk, [ExposureLimit("duration", low=1, relative=True)])))
    assert "Lowering the minimum for duration" in text and "by 0.1 would" in text
    text = " ".join(explain_binding(optimize(df, benchmark, risk, [PositionLimit(0.015)])))
    assert "Raising the most allowed in one bond" in text


def test_only_binding_limits_are_mentioned(universe, benchmark, risk):
    result = optimize(universe, benchmark, risk, LIMITS)
    room = result.report().set_index("limit")["room"]
    for line in explain_binding(result):
        label = re.search(r"for (.+?) \(now", line)
        if label:
            matches = [v for k, v in room.items() if k.removesuffix(" vs benchmark") == label.group(1)]
            assert np.min(np.abs(matches)) < 1e-4


def test_nothing_to_explain_when_the_benchmark_is_matched(small):
    assert "already matches" in explain_binding(optimize(*small))[0]


@pytest.mark.parametrize("limit, words", [
    (PositionLimit(0.02), "no bond above 2%"),
    (GroupLimit("state", high=0.15), "each state at most 15%"),
    (GroupLimit("sector", low=-0.05, high=0.05, relative=True), "each sector within 5% of the benchmark"),
    (GroupLimit("rating", "AA", low=0.1, high=0.4), "rating AA at least 10% and at most 40%"),
    (ExposureLimit("duration", -0.25, 0.25, relative=True), "duration within 0.25 of the benchmark"),
    (ExposureLimit("yield", low=0.0425), "yield at least 4.25%"),
    (ExposureLimit("duration", low=1, relative=True), "duration at least 1 relative to the benchmark"),
])
def test_limits_read_as_plain_english(limit, words):
    assert describe(limit) == words
