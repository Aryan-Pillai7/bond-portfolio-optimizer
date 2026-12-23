# Checks the risk model against full covariance and simulation.

import numpy as np
import pandas as pd
import pytest

from bondopt.risk import build_risk_model


def test_tracking_error_matches_full_covariance(small):
    df, benchmark, risk = small
    active = np.random.default_rng(0).dirichlet(np.ones(len(df))) - benchmark.to_numpy()
    assert risk.tracking_error(active) == pytest.approx(np.sqrt(active @ risk.covariance() @ active))


def test_covariance_is_valid(small):
    cov = small[2].covariance()
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_holding_the_benchmark_has_no_tracking_error(small):
    assert small[2].tracking_error(np.zeros(80)) == 0


def test_risk_adds_up_and_scales(small):
    df, benchmark, risk = small
    active = np.eye(len(df))[0] - benchmark.to_numpy()
    te = risk.tracking_error(active)
    assert sum(risk.variance_by_block(active).values()) == pytest.approx(te**2)
    assert risk.tracking_error(3 * active) == pytest.approx(3 * te)


def test_simulated_returns_have_the_modelled_risk(small):
    df, benchmark, risk = small
    active = np.eye(len(df))[5] - benchmark.to_numpy()
    rng = np.random.default_rng(1)
    factors = rng.standard_normal((40_000, risk.loadings.shape[1]))
    own = rng.standard_normal((40_000, len(df))) * risk.specific
    returns = factors @ (risk.loadings.T @ active) + own @ active
    assert returns.std() == pytest.approx(risk.tracking_error(active), rel=0.02)


def test_one_issuer_is_riskier_than_two(universe):
    row = universe.iloc[0]
    same = pd.DataFrame([row, row], index=["a", "b"])
    different = same.assign(issuer=["X", "Y"])
    shared, split = (build_risk_model(d).variance_by_block([0.5, 0.5]) for d in (same, different))
    assert shared.pop("issuer") == pytest.approx(2 * split.pop("issuer"))
    assert shared == pytest.approx(split)


def test_whole_market_risk_is_plausible(universe, benchmark, risk):
    blocks = risk.variance_by_block(benchmark)
    assert 0.03 < risk.tracking_error(benchmark) < 0.12
    assert blocks["rates"] > 0.8 * sum(blocks.values())


def test_unknown_rating_is_rejected(small):
    with pytest.raises(ValueError, match="unknown rating"):
        build_risk_model(small[0].assign(rating="CCC"))
