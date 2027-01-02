"""Dữ liệu GIẢ."""
import numpy as np
import pandas as pd
import pytest

from data import multi
from features import events_v2


def _px(start, n, level):
    d = pd.bdate_range(start, periods=n).astype("datetime64[us]")
    v = [level * 1.01 ** i for i in range(n)]
    return pd.DataFrame({"date": d, **{c: v for c in multi.COLUMNS[2:7]}, "volume": 1.0})


def test_splice_keeps_proxy_returns_and_etf_levels():
    proxy, etf = _px("2000-01-03", 10, 10.0), _px("2000-01-10", 10, 200.0)
    out = multi.splice(etf, proxy, "SPY", "VFINX")
    assert out["date"].is_unique and out["date"].is_monotonic_increasing
    assert (out["adj_close"].pct_change().dropna() - 0.01).abs().max() < 1e-9
    assert set(out[out["date"] >= etf["date"].iloc[0]]["source"]) == {"SPY"}
    assert set(out[out["date"] < etf["date"].iloc[0]]["source"]) == {"VFINX"}


def test_fred_available_is_after_observation():
    df = multi.parse_fred(b"observation_date,DGS10\n2020-01-03,1.8\n2020-01-06,.\n", "DGS10", 1)
    assert len(df) == 1
    assert df["available"].iloc[0] == pd.Timestamp("2020-01-06")  # thứ Sáu -> thứ Hai


def _world(n=900):
    d = pd.bdate_range("2015-01-01", periods=n).astype("datetime64[us]")
    px = pd.DataFrame({"date": d, "symbol": "A", "close": [10 + i % 7 for i in range(n)], "volume": 1.0})
    px["adj_close"] = px["close"]
    bench = pd.DataFrame({"date": d, "symbol": "^B", "adj_close": 100.0})
    mem = pd.DataFrame({"symbol": "A", "start_date": [d[0]], "end_date": pd.Series([pd.NaT]).astype("datetime64[us]"),
                        "sector": "X"})
    q = pd.date_range("2015-03-31", periods=14, freq="QE").astype("datetime64[us]")
    val = [100 + i * i % 17 for i in range(14)]
    fund = pd.concat([pd.DataFrame({"symbol": "A", "period_end": q, "filed": q + pd.Timedelta(days=30), "field": f,
                                    "value": val if f != "shares_outstanding" else 1e8})
                      for f in ["net_income", "revenue", "shares_outstanding"]], ignore_index=True)
    eps = pd.DataFrame({"symbol": "A", "period_end": q, "filed": q + pd.Timedelta(days=30), "eps": [v / 100 for v in val]})
    issuers = pd.DataFrame({"symbol": ["A"], "cik": [1], "issuer": [1]})
    trades = pd.DataFrame({"cik": 1, "owner": range(30), "relationship": "Officer", "title": "Chief Executive Officer",
                           "filed": d[::30], "trans_date": d[::30], "code": ["P", "S", "P"] * 10, "shares": 100.0, "price": 10.0})
    ann = pd.DataFrame({"symbol": "A", "filed": q + pd.Timedelta(days=25)})
    splits = pd.DataFrame({"date": pd.Series([], dtype="datetime64[us]"), "symbol": pd.Series([], dtype=str),
                           "ratio": pd.Series([], dtype=float)})
    return [mem, px, bench, splits, fund, eps, issuers, trades, ann]


def test_features_ignore_future():
    mem, px, bench, splits, fund, eps, issuers, trades, ann = _world()
    dates = events_v2.month_ends(pd.DatetimeIndex(px["date"]))
    cut = dates[30]
    full = events_v2.build(mem, px, bench, splits, fund, eps, issuers, trades, ann, dates)
    # bỏ mọi hồ sơ nộp từ ngày cut và mọi giá sau cut: kết quả tới cut phải y nguyên
    past = events_v2.build(mem, px[px["date"] <= cut], bench[bench["date"] <= cut], splits, fund[fund["filed"] < cut],
                           eps[eps["filed"] < cut], issuers, trades[trades["filed"] < cut], ann[ann["filed"] < cut],
                           dates[dates <= cut])
    pd.testing.assert_frame_equal(full[full["date"] <= cut].reset_index(drop=True), past.reset_index(drop=True))
    assert full[["sue_eps", "sue_rev", "ann_ret", "ins_buyers_90", "ins_net_mcap_90"]].notna().any().all()


def test_ann_ret_waits_for_session_after_announcement():
    d = pd.bdate_range("2020-01-01", periods=10).astype("datetime64[us]")
    px = pd.DataFrame({"date": d, "symbol": "A", "adj_close": [10, 10, 11, 11, 11, 11, 11, 20, 30, 30]})
    bench = pd.DataFrame({"date": d, "adj_close": 1.0})
    ann = pd.DataFrame({"symbol": "A", "filed": [d[2], d[7]]})
    # ngày tín hiệu: chính ngày công bố thứ hai, phiên sau đó, và ngày sau đó nữa
    rows = pd.DataFrame({"date": [d[2], d[7], d[8], d[9]], "symbol": "A"})
    ret, since = events_v2.announcement_features(rows, ann, px, bench)
    assert np.isnan(ret[0]) and np.isnan(since[0])
    assert ret[1] == pytest.approx(0.1)   # công bố trong ngày tín hiệu: dùng lần trước
    assert ret[2] == pytest.approx(30 / 11 - 1)  # phiên sau công bố đóng cửa đúng ngày tín hiệu
    assert ret[3] == pytest.approx(30 / 11 - 1)
    early, _ = events_v2.announcement_features(rows[:1].assign(date=d[3]), ann, px, bench)
    assert early[0] == pytest.approx(0.1)


def test_insider_counts_only_filed_before_date():
    d = pd.Timestamp("2020-06-30")
    trades = pd.DataFrame({"cik": 1, "owner": [1, 2, 3], "relationship": "Director", "title": "",
                           "filed": [d - pd.Timedelta(days=100), d - pd.Timedelta(days=1), d], "code": "P",
                           "trans_date": d - pd.Timedelta(days=100),
                           "shares": 10.0, "price": 5.0})
    rows = pd.DataFrame({"date": [d], "symbol": ["A"]})
    out = events_v2.insider_features(rows, trades, pd.DataFrame({"symbol": ["A"], "cik": [1]}),
                                     rows.assign(market_cap=1000.0))
    assert out["ins_buyers_90"].iloc[0] == 1 and out["ins_buyers_180"].iloc[0] == 2
    assert out["ins_net_mcap_180"].iloc[0] == 0.1 and out["ins_officer_buy_180"].iloc[0] == 0
