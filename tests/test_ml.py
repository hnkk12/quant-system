"""DỮ LIỆU GIẢ."""
import numpy as np
import pandas as pd
import pytest

from alpha import ml
from data.config import load_config
from tests.sample import _prices
from tests.test_lookahead import assert_no_lookahead

SYMBOLS = [f"FAKE{i:02d}" for i in range(20)]
GRID = [("ridge", {"alpha": 10.0}), ("lgbm", {"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 20})]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2018-01-01", "2022-12-30")
    prices = _prices(rng, SYMBOLS, days)
    prices = prices[~((prices["symbol"] == SYMBOLS[0]) & (prices["date"] > "2020-05-15"))]
    month_ends = pd.Series(days).groupby(pd.Series(days).dt.to_period("M")).max()
    features = pd.MultiIndex.from_product([month_ends, SYMBOLS], names=["date", "symbol"]).to_frame(index=False)
    features["sector"] = np.where(features["symbol"] < "FAKE10", "Tech", "Health")
    features[ml.FEATURES] = rng.normal(size=(len(features), len(ml.FEATURES)))
    return features, prices


def cfg():
    return {**load_config("strategy")["ml"], "min_train_years": 2}


def test_labels_and_purge(data):
    features, prices = data
    samples = ml.make_samples(features, prices)
    d = samples["date"].unique()
    assert (samples.loc[samples["date"] == d[0], "label_end"] == d[3]).all()
    assert samples.loc[samples["date"] >= d[-3], "label"].isna().all()
    dead = samples[(samples["symbol"] == SYMBOLS[0]) & (samples["date"] == "2020-03-31")]
    assert dead["label"].notna().all()  # hết giá trong kỳ vẫn có nhãn
    folds = ml.blocks(samples, 2, 3)
    assert folds and folds[0][0] == 2021
    for year, test, train in folds:
        start = samples.loc[test, "date"].min()
        assert samples.loc[train, "label_end"].max() <= start - pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
        assert samples.loc[train, "date"].max() <= start - pd.DateOffset(months=6) + pd.offsets.MonthEnd(0)
        assert set(samples.loc[test, "date"].dt.to_period("M")) <= set(pd.period_range(f"{year - 1}-12", f"{year}-11", freq="M"))


def test_walk_forward_no_lookahead(data):
    features, prices = data

    def run(features, prices):
        out = ml.walk_forward(features, prices, cfg(), GRID)
        return {k: out[k] for k in ("scores_ridge", "scores_lgbm")}

    assert_no_lookahead(run, {"features": features, "prices": prices}, ["2021-06-30", "2022-03-31"])


def test_reasons(data):
    features, prices = data
    for kind, params in GRID:
        out = ml.latest_reasons(features, prices, cfg(), kind, params)
        assert len(out) == len(SYMBOLS) and out["score"].is_monotonic_decreasing
        assert out[ml.FEATURES].notna().all().all()
    with pytest.raises(ValueError):
        ml.walk_forward(features, prices, {**cfg(), "max_param_sets": 1}, GRID)


def test_grid_size():
    assert len(ml.param_grid()) <= load_config("strategy")["ml"]["max_param_sets"]
