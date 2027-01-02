"""Chạy trọn research và backtest trên dữ liệu GIẢ."""
import numpy as np
import pandas as pd
import pytest

from data import io
from data.io import write_table
from report import build
from report.build import run_backtests, run_research
from tests.test_features import prices_of, quarterly_fundamentals


@pytest.fixture
def fake_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("QF_WORKERS", "1")
    rng = np.random.default_rng(0)

    def walk(names, days):
        return prices_of({s: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, len(days)))) for s in names}, days)

    days, all_days = pd.bdate_range("2022-01-01", "2025-03-31"), pd.date_range("2022-01-01", "2025-03-31")
    symbols = [f"S{i:02d}" for i in range(20)]
    ends = pd.date_range("2022-03-31", "2024-12-31", freq="QE")
    write_table(walk(symbols, days), "stocks_prices")
    write_table(walk(["^SP500TR"], days), "stocks_benchmark")
    write_table(quarterly_fundamentals(symbols, lambda s, i, f: rng.uniform(1e8, 1e9), ends), "fundamentals")
    write_table(pd.DataFrame({"symbol": symbols, "start_date": pd.Timestamp("2022-01-01"), "end_date": pd.NaT,
                              "sector": [f"G{i % 6}" for i in range(20)]}), "membership")
    write_table(pd.DataFrame({"date": pd.to_datetime([]), "symbol": pd.Series([], dtype=str),
                              "ratio": pd.Series([], dtype=float)}), "splits")
    write_table(pd.DataFrame({"symbol": symbols[:2], "cik": [1, 1], "issuer": [1, 1]}), "issuers")
    write_table(walk(["BTCUSDT"] + [f"C{i}USDT" for i in range(7)], all_days), "crypto_spot")
    futures = walk(["BTCUSDT"] + [f"C{i}USDT" for i in range(7)], all_days)
    write_table(futures, "crypto_futures")
    times = pd.date_range("2022-01-01", "2025-03-31", freq="8h")
    write_table(pd.concat([pd.DataFrame({"time": times, "date": times.normalize(), "symbol": s,
                                         "funding_rate": 0.0001}) for s in futures["symbol"].unique()]), "funding")
    write_table(pd.DataFrame({"date": days, **{c: 0.0 for c in ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]},
                              "rf": 0.0001}), "factors")
    return tmp_path


def test_research_end_to_end(fake_dir):
    path, summaries = run_research(out=fake_dir)
    assert set(summaries) == {"stocks", "crypto"} and "Tương quan" in path.read_text(encoding="utf-8")
    assert (summaries["stocks"]["periods"] > 5).all()


@pytest.mark.parametrize("market", ["stocks", "crypto"])
def test_backtest_end_to_end(fake_dir, monkeypatch, market):
    monkeypatch.setattr(build, "CAPITALS", [1e4, 1e8])
    path, results = run_backtests([market], out=fake_dir, experiments=fake_dir / "experiments.csv")
    assert (fake_dir / "risk.html").exists() and len(pd.read_csv(fake_dir / "experiments.csv")) == 3
    assert set(results) == {market} and "Kết luận" in path.read_text(encoding="utf-8")
    result = results[market]
    assert len(result["table"]) == (13 if market == "stocks" else 12)  # (cách + mốc + tham chiếu) x kịch bản
    for run in result["runs"].values():
        assert run.equity["date"].max() < io.holdout_start()
        assert run.equity["date"].iloc[0] == result["start"]
    t = result["table"].set_index(["method", "scenario"])
    double, single = t.xs("cost2x", level=1)["final_usd"], t.xs("base", level=1)["final_usd"]
    assert (double < single[double.index]).all()
    assert (fake_dir / "processed" / "results" / f"{market}_equal_base" / "equity.parquet").exists()


def test_missing_data_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    path, results = run_backtests(out=tmp_path, experiments=tmp_path / "experiments.csv")
    assert not results and "Chưa chạy được" in path.read_text(encoding="utf-8")


def test_cache_key_changes_with_data(fake_dir):
    from report.pipeline import cache_key, cached_features
    key = cache_key("crypto")
    first = cached_features("crypto")
    pd.testing.assert_frame_equal(cached_features("crypto")["scores"], first["scores"])
    prices = io.load_prices("crypto_spot", include_holdout=True)
    write_table(prices.assign(volume=prices["volume"] * 2), "crypto_spot")
    assert cache_key("crypto") != key
