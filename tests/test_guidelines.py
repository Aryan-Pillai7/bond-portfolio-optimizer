# Checks that YAML guidelines become the right limits and mistakes are explained.


import pytest

from bondopt.guidelines import GuidelineError, parse_guidelines
from bondopt.optimizer import optimize


def test_editing_the_text_changes_the_portfolio(small):
    df, benchmark, risk = small
    text = "name: T\nrating:\n  groups:\n    AA: {max: 30%}\n"

    def aa_weight(rules):
        limits = parse_guidelines(rules).to_limits(df)
        return optimize(df, benchmark, risk, limits).weights[df["rating"] == "AA"].sum()

    assert benchmark[df["rating"] == "AA"].sum() > 0.30
    assert aa_weight(text) == pytest.approx(0.30, abs=1e-4)
    assert aa_weight(text.replace("30%", "20%")) == pytest.approx(0.20, abs=1e-4)


@pytest.mark.parametrize("written", ["5%", "0.05", "'5 %'", "5.0%"])
def test_ways_to_write_a_weight(written):
    assert parse_guidelines(f"name: T\nposition: {{max: {written}}}").position.max == pytest.approx(0.05)


def test_misspelt_group_gets_a_suggestion(universe):
    rules = parse_guidelines("name: T\nsector: {groups: {Helthcare: {max: 5%}}}")
    with pytest.raises(GuidelineError, match="Did you mean 'Healthcare'"):
        rules.to_limits(universe)


def test_yaml_cannot_run_code():
    with pytest.raises(GuidelineError, match="not valid YAML"):
        parse_guidelines("name: !!python/object/apply:os.getcwd []")
