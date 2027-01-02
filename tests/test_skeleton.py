import importlib
import subprocess
import sys

import pandas as pd
import pytest

from data import io
from data.config import ROOT, load_config
from data.schema import TABLES, validate
from tests.sample import make_sample


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "run.py"), *args], capture_output=True, text=True, encoding="utf-8")


@pytest.mark.parametrize("name", ["data", "strategy", "risk", "costs"])
def test_config(name):
    assert load_config(name)


def test_config_values():
    w = load_config("strategy")["stocks"]["weights"]
    assert sum(w.values()) == pytest.approx(1)
    h = load_config("data")["holdout"]
    assert io.holdout_start() == pd.Timestamp("2024-12-24")
    assert h["months"] == 24


def test_packages_import():
    for p in ["data", "features", "alpha", "risk", "portfolio", "engine", "evaluation", "monitor", "report"]:
        importlib.import_module(p)


def test_sample_schema_and_seed(sample):
    assert set(sample) == set(TABLES)
    for name, df in sample.items():
        validate(df, name)
        pd.testing.assert_frame_equal(df, make_sample()[name])
    p = sample["stocks_prices"]
    assert (p[["open", "high", "low", "close", "adj_close"]] > 0).all().all()


def test_validate_rejects(sample):
    df = sample["stocks_prices"]
    with pytest.raises(ValueError):
        validate(df.drop(columns="volume"), "stocks_prices")
    with pytest.raises(ValueError):
        validate(pd.concat([df, df.head(1)]), "stocks_prices")


def test_holdout_cut_by_default(sample_dir):
    cut = io.holdout_start()
    for market in ["stocks", "crypto_spot", "crypto_futures"]:
        assert io.load_prices(market)["date"].max() < cut
        assert io.load_prices(market, include_holdout=True)["date"].max() >= cut
    assert io.load_fundamentals()["filed"].max() < cut
    assert io.load_funding()["date"].max() < cut
    assert io.load_factors()["date"].max() < cut
    assert io.load_benchmark("stocks")["date"].max() < cut
    assert set(io.load_benchmark("crypto")["symbol"]) == {"BTCUSDT"}


def test_point_in_time(sample_dir):
    filed = io.load_fundamentals()["filed"].iloc[0]
    assert io.load_fundamentals(asof=filed)["filed"].max() != filed
    assert "FAKED" in set(io.members_on("2023-07-02")["symbol"])
    assert "FAKED" not in set(io.members_on("2023-07-03")["symbol"])


def test_missing_table(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        io.load_prices("stocks")


def test_cli():
    help_ = run("--help")
    assert help_.returncode == 0
    assert "update" in help_.stdout
    for cmd in ["research", "backtest", "holdout", "watchlist", "paper", "monitor"]:
        assert cmd in help_.stdout
