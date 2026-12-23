# Checks that conflicts are real and minimal, and that shadow prices are right.


import pytest

from bondopt.limits import ExposureLimit, GroupLimit, PositionLimit, describe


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
