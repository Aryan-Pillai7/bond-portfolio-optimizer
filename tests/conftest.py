# Shared bond universes, benchmarks and risk models for the tests.

import pytest

from bondopt.universe import generate_universe


@pytest.fixture(scope="session")
def universe():
    return generate_universe()
