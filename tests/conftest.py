# Shared bond universes, benchmarks and risk models for the tests.

import pytest

from bondopt.universe import generate_universe, market_value_benchmark


@pytest.fixture(scope="session")
def universe():
    return generate_universe()


@pytest.fixture(scope="session")
def benchmark(universe):
    return market_value_benchmark(universe)
