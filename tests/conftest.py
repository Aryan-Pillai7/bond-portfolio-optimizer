# Shared bond universes, benchmarks and risk models for the tests.

import pytest

from bondopt.risk import build_risk_model
from bondopt.universe import generate_universe, market_value_benchmark


@pytest.fixture(scope="session")
def universe():
    return generate_universe()


@pytest.fixture(scope="session")
def benchmark(universe):
    return market_value_benchmark(universe)


@pytest.fixture(scope="session")
def risk(universe):
    return build_risk_model(universe)


@pytest.fixture(scope="session")
def small():
    df = generate_universe(80, 25, seed=3)
    return df, market_value_benchmark(df), build_risk_model(df)
