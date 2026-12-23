# Checks that YAML guidelines become the right limits and mistakes are explained.

from pathlib import Path

import pytest

from bondopt.guidelines import GuidelineError, load_guidelines, parse_guidelines
from bondopt.limits import Eligibility, ExposureLimit, GroupLimit, PositionLimit
from bondopt.optimizer import optimize

CORE = Path(__file__).parents[1] / "guidelines" / "core_muni.yaml"


def test_example_file_becomes_the_expected_limits(universe):
    assert load_guidelines(CORE).to_limits(universe) == [
        ExposureLimit("duration", -0.25, 0.25, relative=True),
        PositionLimit(0.02),
        Eligibility("amount_musd", 20),
        GroupLimit("issuer", high=0.02),
        GroupLimit("sector", low=-0.05, high=0.05, relative=True),
        GroupLimit("sector", "Healthcare", high=0.10),
        GroupLimit("state", high=0.15),
        GroupLimit("state", "IL", high=0.05),
        GroupLimit("rating", "BBB", high=0.05),
    ]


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


@pytest.mark.parametrize("text, message", [
    ("name: T\nposition: {max: 5}", "position > max: 5 is outside 0% to 100%"),
    ("name: T\nposition: {max: -1%}", "outside 0% to 100%"),
    ("name: T\nposition: {max: lots}", "'lots' is not a weight"),
    ("name: T\nposition: {max: yes}", "write a weight such as 5%"),
    ("name: T\nposition: {max: .nan}", "outside 0% to 100%"),
    ("name: T\nsectors: {band: 5%}", "sectors: unknown setting"),
    ("name: T\nsector: {bnad: 5%}", "sector > bnad: unknown setting"),
    ("name: T\nstate: {groups: {CA: {min: 9%, max: 3%}}}", "min 0.09 is above max 0.03"),
    ("name: T\nstate: {groups: {CA: {}}}", "give a min, a max or both"),
    ("name: T\nduration: {band: -1}", "duration > band"),
    ("position: {max: 5%}", "name: Field required"),
    ("name: T\nstate: {each_max: 5%}\nstate: {each_max: 50%}", "'state' appears twice"),
    ("name: T\nstate: {groups: {CA: {max: 5%}, CA: {max: 50%}}}", "'CA' appears twice"),
    ("name: [", "not valid YAML"),
    ("", "expected sections"),
    ("- a\n- b", "expected sections"),
])
def test_mistakes_say_where_they_are(text, message):
    with pytest.raises(GuidelineError) as error:
        parse_guidelines(text)
    assert message in str(error.value)


def test_misspelt_group_gets_a_suggestion(universe):
    rules = parse_guidelines("name: T\nsector: {groups: {Helthcare: {max: 5%}}}")
    with pytest.raises(GuidelineError, match="Did you mean 'Healthcare'"):
        rules.to_limits(universe)


def test_error_names_the_file(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: T\nposition: {max: 5}")
    with pytest.raises(GuidelineError, match="bad.yaml: position"):
        load_guidelines(path)


def test_yaml_cannot_run_code():
    with pytest.raises(GuidelineError, match="not valid YAML"):
        parse_guidelines("name: !!python/object/apply:os.getcwd []")
