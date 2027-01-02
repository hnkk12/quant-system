"""DỮ LIỆU GIẢ. Phương án F0 không nhìn trước, gộp đường vốn đúng, tiền mặt nhận lãi."""
import numpy as np
import pandas as pd
import pytest

from alpha import plans
from data.config import load_config
from engine.backtest import run_backtest
from tests.sample import _prices, make_sample
from tests.test_lookahead import assert_no_lookahead

COINS = [plans.BTC, plans.ETH, "FAKE1USDT", "FAKE2USDT"]


def test_crypto_plans_no_lookahead():
    prices = _prices(np.random.default_rng(5), COINS, pd.date_range("2020-01-01", "2022-12-31"))
    cfg = {**load_config("data")["universe"]["crypto"], "min_listing_days": 30}
    limits = load_config("risk")["limits"]["crypto"]

    def run(prices):
        dates = plans.weekly_dates(prices["date"], "2021-01-04")
        return {"c2": plans.coin_filter(prices, dates, [plans.BTC, plans.ETH]),
                "c3": plans.trend_basket(prices, dates[::4], cfg, limits),
                "c4": plans.vol_target(prices, dates)}

    assert_no_lookahead(run, {"prices": prices}, ["2021-06-30", "2022-02-28"])
    out = run(prices)
    for w in out.values():
        assert (w["weight"] >= 0).all() and (w.groupby("signal_date")["weight"].sum() <= 1 + 1e-9).all()
    assert out["c3"]["weight"].max() <= limits["max_weight"] + 1e-9


def test_stock_plans_no_lookahead():
    rng = np.random.default_rng(6)
    days = pd.bdate_range("2020-01-01", "2022-12-30")
    index = _prices(rng, ["^SP500TR"], days)
    ends = pd.Series(days).groupby(pd.Series(days).dt.to_period("M")).max()
    features = pd.MultiIndex.from_product([ends, [f"FAKE{i:02d}" for i in range(12)]],
                                          names=["date", "symbol"]).to_frame(index=False)
    features["sector"] = np.where(features["symbol"] < "FAKE06", "Tech", "Health")
    for c in ("vol", "mom_12_1", "roe", "fcf_margin", "log_market_cap"):
        features[c] = rng.normal(size=len(features))

    def run(features, benchmark):
        dates = pd.DatetimeIndex(features["date"].unique())
        up = plans.above_ma(benchmark).iloc[:, 0]
        return {"s1": plans.top_equal(features, dates, "vol", 6, ascending=True),
                "s2": plans.top_equal(features, dates, "mom_12_1", 6, market_up=up),
                "s3": plans.top_equal(features, dates, "quality", 6),
                "s4": plans.index_filter(benchmark, dates)}

    assert_no_lookahead(run, {"features": features, "benchmark": index}, ["2021-06-30", "2022-02-28"])
    s1 = run(features, index)["s1"]
    assert s1.groupby("signal_date").size().max() <= 6 and s1["weight"].max() == pytest.approx(1 / 6)


def test_combine_and_shift():
    days = pd.bdate_range("2021-01-01", "2021-12-31")
    a = pd.Series(np.linspace(100, 200, len(days)), index=days)
    flat = pd.Series(100.0, index=days)
    # không phí, không cân lại giữa chừng ở phần đứng yên: 50% tăng gấp đôi trong quý đầu
    free = plans.combine({"a": a}, {"a": 1.0}, {"a": 0.0}, days)
    assert free.iloc[-1] == pytest.approx(2.0)
    paid = plans.combine({"a": a, "b": flat}, {"a": 0.5, "b": 0.5}, {"a": 0.01, "b": 0.01}, days)
    assert paid.iloc[0] == pytest.approx(1 - 0.01) and paid.iloc[-1] < 1.5
    rf = pd.Series(0.001, index=days)
    assert plans.combine({"a": flat}, {"a": 0.0}, {"a": 0.0}, days, rf).iloc[-1] == pytest.approx(1.001 ** (len(days) - 1))
    w = pd.DataFrame({"signal_date": [days[0]], "symbol": "X", "weight": 1.0})
    assert plans.shift_dates(w, days, 5)["signal_date"].iloc[0] == days[5]


def test_cash_earns_rate():
    prices = make_sample()["stocks_prices"]
    days = pd.DatetimeIndex(prices["date"].unique())
    weights = pd.DataFrame({"signal_date": [days[0]], "symbol": "CASH", "weight": 0.0})
    rate = pd.Series(0.0001, index=days)
    equity = run_backtest(weights, prices, load_config("costs"), 10000, cash_rate=rate).equity["equity"]
    assert equity.iloc[-1] == pytest.approx(10000 * 1.0001 ** (len(equity) - 1))
    assert run_backtest(weights, prices, load_config("costs"), 10000).equity["equity"].iloc[-1] == 10000
