import numpy as np
import pandas as pd
import pytest

from alpha import crypto as alpha_crypto
from alpha import stocks as alpha_stocks
from alpha.analysis import forward_returns, ic_summary, newey_west_t, quantiles
from data.schema import FUNDAMENTAL_FIELDS
from evaluation.metrics import daily_rf, performance
from features.fundamental import fundamental_features
from features.preprocess import process
from features.price import price_features, signal_dates
from features.universe import crypto_universe, excluded_crypto, stock_universe
from tests.test_lookahead import assert_no_lookahead

DAYS = pd.bdate_range("2021-01-01", "2023-12-29")


def prices_of(series, days=DAYS, volume=1e6):
    return pd.concat([pd.DataFrame({"date": days, "symbol": s, "open": c, "high": c, "low": c, "close": c,
                                    "adj_close": c, "volume": volume}) for s, c in series.items()],
                     ignore_index=True)


def random_prices(n, seed=0, days=DAYS):
    rng = np.random.default_rng(seed)
    return prices_of({f"S{i:02d}": 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, len(days)))) for i in range(n)},
                     days)


def quarterly_fundamentals(symbols, values, ends=None, lag=40):
    ends = ends if ends is not None else pd.date_range("2021-03-31", "2023-12-31", freq="QE")
    rows = [(s, q, q + pd.Timedelta(days=lag), f, float(values(s, i, f)))
            for s in symbols for i, q in enumerate(ends) for f in FUNDAMENTAL_FIELDS]
    return pd.DataFrame(rows, columns=["symbol", "period_end", "filed", "field", "value"])


NO_SPLITS = pd.DataFrame({"date": pd.to_datetime([]), "symbol": [], "ratio": []})


def test_signal_dates_drop_unfinished_period():
    got = signal_dates(pd.bdate_range("2023-01-02", "2023-05-15"), "M")
    assert list(got.strftime("%m-%d")) == ["01-31", "02-28", "03-31", "04-28"]
    assert list(signal_dates(pd.bdate_range("2023-01-02", "2023-06-30"), "Q").month) == [3, 6]
    assert list(signal_dates(pd.date_range("2023-01-01", "2023-04-28"), "M", crypto=True).month) == [1, 2, 3]


def test_momentum_and_trend_hand():
    close = 100 * 1.001 ** np.arange(len(DAYS))
    p = prices_of({"A": close})
    t = pd.Timestamp("2023-06-30")
    row = price_features(p, p, [t]).iloc[0]
    at = lambda d: close[DAYS.searchsorted(pd.Timestamp(d), side="right") - 1]
    assert row["mom_12_1"] == pytest.approx(at("2023-05-30") / at("2022-06-30") - 1)
    assert row["mom_6"] == pytest.approx(at(t) / at("2022-12-30") - 1)
    assert row["above_ma200"]
    q = random_prices(1)
    assert price_features(q, q, [t]).iloc[0]["beta"] == pytest.approx(1)


def test_fundamentals_point_in_time_ttm_and_split():
    values = lambda s, i, f: {"equity": 500, "total_assets": 1000, "shares_outstanding": 10}.get(f, 10 * (i + 1))
    f = quarterly_fundamentals(["A"], values)
    prices = prices_of({"A": np.full(len(DAYS), 20.0)})
    splits = pd.DataFrame({"date": pd.to_datetime(["2023-08-01"]), "symbol": ["A"], "ratio": [2.0]})
    # quý thứ 8 (kết thúc 31/12/2022) nộp 09/02/2023: đúng ngày nộp thì chưa dùng được
    before, after = (fundamental_features(f, prices, splits, [d], mcap_bounds=None).iloc[0] for d in ("2023-02-09", "2023-02-10"))
    assert before["roe"] == pytest.approx((40 + 50 + 60 + 70) / 500)
    assert after["roe"] == pytest.approx((50 + 60 + 70 + 80) / 500)
    assert after["market_cap"] == pytest.approx(20 * 10 * 2)
    assert after["ep"] == pytest.approx(260 / 400)
    assert after["rev_growth"] == pytest.approx(260 / 100 - 1)
    assert after["fcf_margin"] == pytest.approx(0)


def test_fundamentals_gap_stale_and_negative_equity():
    values = lambda s, i, f: -5 if f == "equity" else 10
    f = quarterly_fundamentals(["A"], values)
    prices = prices_of({"A": np.full(len(DAYS), 20.0)})
    row = fundamental_features(f, prices, NO_SPLITS, ["2023-03-31"], mcap_bounds=None).iloc[0]
    assert np.isnan(row["roe"]) and row["ep"] > 0
    gap = f[f["period_end"] != "2022-06-30"]  # thiếu một quý: không cộng bù
    assert np.isnan(fundamental_features(gap, prices, NO_SPLITS, ["2023-03-31"], mcap_bounds=None)["ep"].iloc[0])
    old = f[f["period_end"] < "2022-07-01"]
    assert fundamental_features(old, prices, NO_SPLITS, ["2023-06-30"]).empty


def test_market_cap_guard():
    def values(s, i, f):
        if f != "shares_outstanding":
            return 1e8
        if s == "UNIT" and i >= 6:  # hồ sơ từ quý 7 sai đơn vị x1000
            return 1e11
        return 10 if s == "TINY" else 1e8

    f = quarterly_fundamentals(["OK", "UNIT", "TINY"], values)
    prices = prices_of({s: np.full(len(DAYS), 20.0) for s in ["OK", "UNIT", "TINY"]})
    got = fundamental_features(f, prices, NO_SPLITS, ["2022-06-30", "2022-12-30"])
    bad = got.set_index(["date", "symbol"])["bad_mcap"]
    assert list(bad[pd.Timestamp("2022-06-30")][["OK", "UNIT", "TINY"]]) == [False, False, True]
    assert bad[pd.Timestamp("2022-12-30"), "UNIT"]
    assert got.loc[got["bad_mcap"], ["market_cap", "ep", "bp"]].isna().all().all()


def test_stock_universe():
    p = prices_of({"A": np.full(len(DAYS), 100.0), "B": np.full(len(DAYS), 3.0), "C": np.full(len(DAYS), 100.0)})
    p.loc[p["symbol"] == "C", "volume"] = 10
    members = pd.DataFrame({"symbol": ["A", "B", "C"], "start_date": pd.to_datetime(["2021-01-01"] * 3),
                            "end_date": pd.to_datetime(["2023-01-01", None, None]), "sector": ["x", "x", "x"]})
    cfg = {"adv_window_days": 60, "min_price_usd": 5, "min_adv_usd": 1e6}
    splits = pd.DataFrame({"date": pd.to_datetime(["2023-03-01"]), "symbol": ["B"], "ratio": [4.0]})
    u = stock_universe(p, members, splits, ["2022-06-30", "2023-06-30"], cfg)
    assert list(zip(u["date"].dt.year, u["symbol"])) == [(2022, "A"), (2022, "B")]  # B: 3*4 trước khi tách


def test_crypto_universe_exclusions_and_age():
    names = ["BTCUSDT", "BTCUPUSDT", "JUPUSDT", "USDCUSDT", "AAPLBUSDT", "BNBUSDT", "ETHBTC"]
    cfg = {"quote": "USDT", "exclude_stablecoins": ["USDC"], "leveraged_suffixes": ["UP"],
           "exclude_tokenized_stocks": ["AAPLB"], "volume_window_days": 30, "min_listing_days": 200, "top_n": 2}
    assert excluded_crypto(names, cfg) == {"BTCUPUSDT", "USDCUSDT", "AAPLBUSDT", "ETHBTC"}
    days = pd.date_range("2022-01-01", "2022-12-31")
    p = prices_of({"BTCUSDT": np.full(365, 3.0), "JUPUSDT": np.full(365, 2.0), "BNBUSDT": np.full(365, 1.0)}, days)
    young = prices_of({"NEWUSDT": np.full(100, 100.0)}, days[-100:])
    u = crypto_universe(pd.concat([p, young]), ["2022-03-31", "2022-12-31"], cfg)
    assert list(u["symbol"]) == ["BTCUSDT", "JUPUSDT"] and (u["date"].dt.month == 12).all()


def test_process_neutralizes():
    rng = np.random.default_rng(0)
    sectors = pd.Series(rng.choice(["a", "b"], 50))
    size = pd.Series(rng.normal(20, 1, 50))
    s = pd.Series(rng.normal(0, 1, 50) + size + (sectors == "a") * 5)
    s[3] = np.nan
    out = process(s, sectors, size)
    assert np.isnan(out[3]) and out.std() == pytest.approx(1)
    np.testing.assert_allclose(out.groupby(sectors).mean(), 0, atol=1e-9)
    assert abs(out.corr(size)) < 1e-9


def test_stock_score_negative_earnings_and_missing():
    g = pd.DataFrame({"date": DAYS[0], "symbol": list("ABCDEF"), "sector": "x",
                      "mom_12_1": [0.1, 0.2, 0.3, 0.4, 0.5, np.nan], "roe": [0.1, np.nan, 0.3, 0.1, 0.2, 0.2],
                      "fcf_margin": [0.1, 0.2, 0.1, 0.3, 0.2, 0.2], "ep": [0.05, 0.02, -0.5, -0.01, 0.08, 0.05],
                      "log_market_cap": [20.0, 21, 22, 20.5, 21.5, 22]})
    scores, log = alpha_stocks.score(g, {"momentum": 0.4, "quality": 0.3, "value": 0.3})
    value = scores.set_index("symbol")["value"]
    assert "F" not in value.index and "B" in value.index  # B thiếu ROE nhưng còn biên FCF
    assert value["C"] == value["D"] == value.min()
    assert "loại 1/6" in log["message"].iloc[0]
    row = scores.iloc[0]
    assert row["score"] == pytest.approx(0.4 * row["momentum"] + 0.3 * row["quality"] + 0.3 * row["value"])


def test_crypto_score_filters_trend():
    f = pd.DataFrame({"date": DAYS[0], "symbol": ["A", "B", "C"], "mom_6": [0.5, 0.9, np.nan],
                      "ma_ratio": [0.1, -0.1, 0.2], "above_ma200": [True, False, True]})
    assert list(alpha_crypto.score(f)["symbol"]) == ["A"]


def test_analysis():
    p = random_prices(20)
    dates = signal_dates(p["date"], "M")
    fwd = forward_returns(p, dates, 1)
    assert fwd["date"].max() == pd.Timestamp("2023-11-30")  # tháng 12 chưa có nhãn
    assert forward_returns(p, dates, 6)["date"].max() == pd.Timestamp("2023-06-30")
    perfect = fwd.rename(columns={"date": "signal_date", "fwd": "score"})
    s = ic_summary(perfect, p, ["score"], horizons=(1,)).iloc[0]
    assert s["ic"] == pytest.approx(1) and s["rank_ic"] == pytest.approx(1)
    groups, stats = quantiles(perfect, fwd)
    assert groups.is_monotonic_increasing and stats["spread"] > 0 and 0 < stats["turnover"] <= 1
    x = np.array([1.0, 2, 3, 4])
    assert newey_west_t(x, 0) == pytest.approx(2.5 / np.sqrt(1.25 / 4))
    assert abs(newey_west_t(x, 1)) < abs(newey_west_t(x, 0))


def test_metrics_hand():
    equity = pd.Series([100, 110, 99, 121.0], index=pd.to_datetime(["2020-01-01", "2020-05-01", "2020-09-01",
                                                                     "2021-01-01"]))
    m = performance(equity, 252, benchmark=equity)
    assert m["total_return"] == pytest.approx(0.21) and m["max_drawdown"] == pytest.approx(0.1)
    assert m["cagr"] == pytest.approx(1.21 ** (365.25 / 366) - 1)
    r = np.array([0.1, -0.1, 121 / 99 - 1])
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert m["sortino"] == pytest.approx(r.mean() / np.sqrt(0.01 / 3) * np.sqrt(252))
    assert m["tracking_error"] == 0
    factors = pd.DataFrame({"date": pd.to_datetime(["2020-01-03"]), "rf": [0.001]})
    got = daily_rf(factors, pd.date_range("2020-01-03", "2020-01-05"), 365)
    np.testing.assert_allclose(got, 0.001 * 252 / 365)


def test_features_and_alpha_no_lookahead():
    prices = random_prices(12, days=pd.bdate_range("2021-01-01", "2023-06-30"))
    symbols = sorted(prices["symbol"].unique())
    rng = np.random.default_rng(1)
    fundamentals = quarterly_fundamentals(symbols, lambda s, i, f: rng.uniform(1e8, 1e9))
    members = pd.DataFrame({"symbol": symbols, "start_date": pd.Timestamp("2021-01-01"),
                            "end_date": pd.NaT, "sector": [f"G{i % 3}" for i in range(12)]})
    cfg = {"adv_window_days": 60, "min_price_usd": 5, "min_adv_usd": 1e6}
    dates = signal_dates(prices["date"], "M")[13::2]

    def fn(prices, fundamentals):
        past = dates[dates <= prices["date"].max()]
        u = stock_universe(prices, members, NO_SPLITS, past, cfg)
        pf = price_features(prices, prices[prices["symbol"] == symbols[0]], past)
        ff = fundamental_features(fundamentals, prices, NO_SPLITS, past)
        features = u.merge(pf, on=["date", "symbol"]).merge(ff, on=["date", "symbol"], how="left")
        scores, _ = alpha_stocks.score(features, {"momentum": 0.4, "quality": 0.3, "value": 0.3})
        return {"features": features, "scores": scores, "crypto": alpha_crypto.score(features)}

    assert_no_lookahead(fn, {"prices": prices, "fundamentals": fundamentals},
                        [dates[1], dates[3] + pd.Timedelta(days=12), dates[5]])
