# Checks that the synthetic bonds are repeatable and realistic.

import pandas as pd
import pytest

from bondopt.bonds import Bond
from bondopt.universe import (
    CURVE, KRD_COLUMNS, RATING_MIX, SECTOR_MIX, STATE_MIX, generate_universe, price_universe,
)


def test_same_seed_same_universe():
    a, b, c = generate_universe(300, 60, 1), generate_universe(300, 60, 1), generate_universe(300, 60, 2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_shape_and_sane_values(universe):
    assert len(universe) == 2000 and universe.index.is_unique
    assert not universe.isna().any().any()
    assert universe["issuer"].nunique() == 300
    assert universe["maturity"].between(1, 30).all()
    assert universe["clean_price"].between(60, 150).all()
    assert universe["yield"].between(0.02, 0.07).all()
    assert (universe["duration"] > 0).all() and (universe["duration"] < universe["maturity"]).all()


def test_every_group_is_present(universe):
    for column, mix in [("rating", RATING_MIX), ("sector", SECTOR_MIX), ("state", STATE_MIX)]:
        assert set(universe[column]) == set(mix)
        assert universe[column].value_counts().min() >= 20


def test_an_issuer_has_one_state_sector_and_rating(universe):
    assert (universe.groupby("issuer")[["state", "sector", "rating"]].nunique() == 1).all().all()


def test_worse_ratings_yield_more_than_the_curve(universe):
    spread = universe.groupby("rating")["spread"].mean()
    assert spread["AAA"] < spread["AA"] < spread["A"] < spread["BBB"]


def test_table_agrees_with_bond_maths(universe):
    for _, row in universe.sample(20, random_state=0).iterrows():
        bond = Bond(row["coupon"], row["maturity"])
        assert bond.dirty_price(row["yield"]) == pytest.approx(row["dirty_price"])
        assert bond.curve_price(CURVE, row["spread"]) == pytest.approx(row["dirty_price"])
        assert row[list(KRD_COLUMNS)].sum() == pytest.approx(row["duration"])


def test_repricing_is_repeatable_and_reacts_to_spread(small):
    df = small[0]
    pd.testing.assert_frame_equal(price_universe(df), df)
    wider = price_universe(df.assign(spread=df["spread"] + 0.01))
    assert (wider["dirty_price"] < df["dirty_price"]).all()


def test_benchmark_is_market_value_weighted(universe, benchmark):
    assert benchmark.sum() == pytest.approx(1)
    a, b = universe.iloc[0], universe.iloc[1]
    expected = a["amount_musd"] * a["dirty_price"] / (b["amount_musd"] * b["dirty_price"])
    assert benchmark.iloc[0] / benchmark.iloc[1] == pytest.approx(expected)


def test_impossible_sizes_are_rejected():
    with pytest.raises(ValueError):
        generate_universe(10, 20)
