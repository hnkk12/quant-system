import pandas as pd
import pytest

from data import crypto, download, fetch, fundamentals, quality, universe


def day(s):
    return pd.Timestamp(s)


# ---------- phân tích file ----------
def test_parse_klines_ms_and_us():
    rows = pd.DataFrame([[1_700_000_000_000, "1", "2", "0.5", "1.5", "10"],
                         [1_735_689_600_000_000, "3", "4", "2", "3.5", "20"]])
    df = crypto.parse_klines(rows, "XUSDT")
    assert list(df["date"]) == [day("2023-11-14"), day("2025-01-01")]
    assert (df["adj_close"] == df["close"]).all()


def test_parse_french():
    text = "junk\n\n,Mkt-RF,SMB,RF\n20240102, 1.00,-0.50, 0.02\n20240103,-99.99, 0.10, 0.02\n\nCopyright\n"
    df = download.parse_french(text)
    assert list(df.columns) == ["date", "mkt_rf", "smb", "rf"]
    assert df["mkt_rf"].iloc[0] == pytest.approx(0.01) and pd.isna(df["mkt_rf"].iloc[1])


def test_parse_yahoo_drops_missing_and_reads_splits():
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    raw = pd.DataFrame({"Open": [1, 2, None], "High": [1, 2, 3], "Low": [1, 2, 3], "Close": [1, 2, 3],
                        "Adj Close": [1, 2, 3], "Volume": [5, 5, 5], "Stock Splits": [0, 2.0, 0]}, index=idx)
    p, s = download.parse_yahoo(raw, "A")
    assert len(p) == 2 and s["ratio"].tolist() == [2.0]


def test_parse_wiki():
    text = ('{| class="wikitable sortable"\n|-\n! Symbol\n|-\n| {{NyseSymbol|BRK.B}} || [[Berkshire]] || Financials '
            '|| x || 0001067983\n|-\n| {{NasdaqSymbol|AAPL}}\n|[[Apple Inc.]]\n|[[Information Technology]]\n|320193\n'
            '|-\n|}')
    t = universe.parse_wiki(text)
    assert t["symbol"].tolist() == ["BRK-B", "AAPL"]
    assert t["sector"].tolist() == ["Financials", "Information Technology"]
    assert t["cik"].iloc[0] == 1067983


# ---------- thành viên, vũ trụ ----------
def test_rename_override_merge():
    renames = [(day("2022-06-09"), "FB", "META")]
    iv = pd.DataFrame({"ticker": ["FB", "META", "IR"], "company": "x",
                       "start_date": [day("2013-01-01"), day("2022-06-09"), day("2010-01-01")],
                       "end_date": [day("2022-06-09"), pd.NaT, pd.NaT]})
    d = universe.build_intervals(iv, renames, day("2016-01-01"))
    d = universe.apply_overrides(d, [{"ticker": "IR", "before": "2020-03-03", "symbol": "TT"}])
    m = universe.merge_intervals(d)
    assert m["symbol"].tolist() == ["IR", "META", "TT"]
    assert m.loc[m.symbol == "IR", "start_date"].item() == day("2020-03-03")
    assert m.loc[m.symbol == "META", "start_date"].item() == day("2013-01-01")


def test_reused_ticker_detected():
    dates = pd.Series(pd.bdate_range("2018-01-01", "2018-03-01"))
    assert not download.overlaps(dates, [(day("2012-01-01"), day("2016-05-03"))])
    assert download.overlaps(dates, [(day("2018-02-01"), pd.NaT)])


def test_crypto_universe_uses_only_past():
    dates = pd.date_range("2022-01-01", periods=120)
    p = pd.concat([pd.DataFrame({"date": dates, "symbol": s, "close": 1.0, "volume": v})
                   for s, v in [("A", 100.0), ("B", 50.0), ("C", 10.0)]])
    cfg = {"volume_window_days": 30, "min_listing_days": 60, "top_n": 2}
    u = universe.crypto_universe(p, cfg)
    assert u["date"].min() == dates[61] and set(u["symbol"]) == {"A", "B"}
    future = p.copy()
    future.loc[(future.symbol == "C") & (future.date > dates[90]), "volume"] = 1e9
    pd.testing.assert_frame_equal(u[u.date <= dates[90]],
                                  universe.crypto_universe(future, cfg).query("date <= @dates[90]"))


def test_redenominate_and_new_token():
    df = pd.DataFrame({"date": pd.to_datetime(["2021-06-14", "2021-06-18"]), "symbol": "SUNUSDT",
                       **{c: [27.0, 0.03] for c in ["open", "high", "low", "close", "adj_close"]}, "volume": [1.0, 1000.0]})
    out = crypto.redenominate(df, [{"symbol": "SUNUSDT", "date": "2021-06-18", "ratio": 1000}])
    assert out["close"].tolist() == pytest.approx([0.027, 0.03]) and out["volume"].tolist() == [1000, 1000]
    new = crypto.split_new_token(df, [{"symbol": "SUNUSDT", "date": "2021-06-18", "new_symbol": "SUN2USDT"}])
    assert new["symbol"].tolist() == ["SUNUSDT", "SUN2USDT"]


# ---------- fundamentals point-in-time ----------
def fact(start, end, val, filed):
    d = {"end": end, "val": val, "filed": filed}
    return {**d, "start": start} if start else d


def facts(**tags):
    return {"facts": {"us-gaap": {t: {"units": {"USD": rows}} for t, rows in tags.items()}}}


NO_SPLITS = pd.DataFrame({"date": pd.to_datetime([]), "symbol": [], "ratio": []})


def test_quarters_from_cumulative_first_publication():
    cfo = [fact("2023-01-01", "2023-03-31", 10, "2023-05-01"),
           fact("2023-01-01", "2023-06-30", 25, "2023-08-01"),
           fact("2023-01-01", "2023-09-30", 45, "2023-11-01"),
           fact("2023-01-01", "2023-12-31", 70, "2024-02-01"),
           fact("2023-01-01", "2023-03-31", 99, "2024-05-01")]  # bản sửa: phải bỏ
    df = fundamentals.extract([facts(NetCashProvidedByUsedInOperatingActivities=cfo)], "A", NO_SPLITS)
    assert df["value"].tolist() == [10, 15, 20, 25]
    assert df["filed"].tolist() == [day(x) for x in ["2023-05-01", "2023-08-01", "2023-11-01", "2024-02-01"]]


def test_q4_from_annual_and_tag_change():
    old = [fact("2023-01-01", "2023-03-31", 10, "2023-05-01"), fact("2023-04-01", "2023-06-30", 11, "2023-08-01"),
           fact("2023-07-01", "2023-09-30", 12, "2023-11-01")]
    new = [fact("2023-01-01", "2023-12-31", 50, "2024-02-01"),
           fact("2023-01-01", "2023-03-31", 999, "2024-05-01")]
    df = fundamentals.extract([facts(SalesRevenueNet=old, Revenues=new)], "A", NO_SPLITS)
    assert df["value"].tolist() == [10, 11, 12, 17]


def test_shares_restated_after_split_brought_back():
    doc = {"facts": {"us-gaap": {"WeightedAverageNumberOfSharesOutstandingBasic": {"units": {"shares": [
        fact("2023-01-01", "2023-03-31", 2_000_000, "2023-05-01")]}}}}}
    splits = pd.DataFrame({"date": [day("2023-04-15")], "symbol": ["A"], "ratio": [2.0]})
    assert fundamentals.extract([doc], "A", splits)["value"].tolist() == [1_000_000]


def test_sec_requires_email(monkeypatch):
    monkeypatch.delenv("SEC_CONTACT_EMAIL", raising=False)
    with pytest.raises(RuntimeError, match="SEC_CONTACT_EMAIL"):
        fundamentals.user_agent()


# ---------- tải ----------
def test_no_redownload(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(fetch, "get", lambda url, **kw: calls.append(url) or b"x")
    for _ in range(2):
        fetch.fetch("src/a.txt", "https://e/a")
        fetch.fetch("src/b.txt", "https://e/b", refresh=True)
    assert len(calls) == 2
    assert (tmp_path / "raw" / "manifest" / "src.jsonl").read_text().count("sha256") == 2


# ---------- cổng: mỗi cổng bắt được lỗi cố ý ----------
def clean(sample):
    return {k: sample[k] for k in ["stocks_prices", "stocks_benchmark", "crypto_spot"]}


def gates(tables):
    return set(quality.run(tables, quality.load_reviewed("không-có.csv"))[0]["gate"])


def test_gates_pass_on_clean(sample):
    assert gates(clean(sample)) == set()


@pytest.mark.parametrize("gate,break_", [
    ("trùng khóa", lambda p: pd.concat([p, p.iloc[[5]]])),
    ("giá âm/0/thiếu", lambda p: p.assign(open=p["open"].where(p.index != 5, 0.0))),
    ("nhảy giá", lambda p: p.assign(adj_close=p["adj_close"].where(p.index != 5, p["adj_close"] * 3))),
    ("ngày hổng", lambda p: p.drop(index=range(10, 20))),
])
def test_gate_catches(sample, gate, break_):
    t = clean(sample)
    t["stocks_prices"] = break_(t["stocks_prices"])
    assert gate in gates(t)


def test_coverage_gate(sample):
    cov = quality.fundamental_coverage(sample["fundamentals"], sample["membership"], sample["stocks_prices"],
                                       "2023-03-01", "2024-12-31")
    assert quality.check_coverage(cov, 0.8).empty
    f = sample["fundamentals"]
    cov = quality.fundamental_coverage(f[f.field != "equity"], sample["membership"], sample["stocks_prices"],
                                       "2023-03-01", "2024-12-31")
    assert "equity=0%" in quality.check_coverage(cov, 0.8)["detail"].iloc[0]


def test_reviewed_only_that_case(sample):
    p = sample["stocks_prices"]
    found = quality.jumps(p.assign(adj_close=p["adj_close"].where(p.index != 5, p["adj_close"] * 3)),
                          "stocks_prices", 0.5)
    ok = pd.DataFrame([("jump", "stocks_prices", found.symbol.iloc[0], found.date.iloc[0], "that", "x")],
                      columns=["gate", "table", "symbol", "date", "verdict", "evidence"])
    assert len(quality.unreviewed(found, ok)) == len(found) - 1


def test_apply_reviewed_fixes_adj():
    p = pd.DataFrame({"date": pd.to_datetime(["2016-07-01", "2016-07-05"]), "symbol": "DHR",
                      "close": [68.0, 71.0], "adj_close": [42.0, 68.0]})
    r = pd.DataFrame([("jump", "stocks_prices", "DHR", day("2016-07-05"), "sua_adj", "x")],
                     columns=["gate", "table", "symbol", "date", "verdict", "evidence"])
    out = quality.apply_reviewed(p, "stocks_prices", r)
    assert out["adj_close"].iloc[1] / out["adj_close"].iloc[0] == pytest.approx(71 / 68)


# ---------- số cổ phiếu, vốn hóa ----------
def shares(filed, val):
    return pd.DataFrame({"filed": pd.to_datetime(filed), "val": val})


def test_fix_units_uses_only_past():
    df = shares(["2020-01-01", "2020-04-01", "2020-07-01"], [1.9e8, 1.9e14, 1.9e5])
    assert fundamentals.fix_units(df)["val"].tolist() == pytest.approx([1.9e8] * 3)
    brk = shares(["2020-01-01", "2020-04-01", "2020-07-01"], [1.6e6, 1.6e6, 1.6e12])
    assert fundamentals.fix_units(brk)["val"].tolist() == pytest.approx([1.6e6] * 3)


def test_drop_outliers_within_filing():
    df = shares(["2020-01-01"] * 3, [2.4e7, 4.7e8, 4.8e8])
    assert fundamentals.drop_outliers(df)["val"].tolist() == [4.7e8, 4.8e8]


def test_market_cap_gate():
    caps = pd.DataFrame({"symbol": "A", "date": pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30"]),
                         "shares": [1e8, 1e11, 1e8], "cap": [1e10, 1e16, 1e10]})
    found = quality.check_market_cap(caps, 5e8, 1.5e13, 4)
    assert found["gate"].tolist() == ["vốn hóa", "số cổ phiếu nhảy", "số cổ phiếu nhảy"]


def test_real_split():
    assert all(fundamentals.real_split(r) for r in [2, 0.125, 0.3775, 1.5])
    assert not any(fundamentals.real_split(r) for r in [1.319, 0.8757])


def test_stock_contracts_skip_coins_and_non_stocks():
    def x(symbol, base, kind="EQUITY"):
        return {"symbol": symbol, "baseAsset": base, "quoteAsset": "USDT", "underlyingType": kind,
                "contractType": "TRADIFI_PERPETUAL"}
    info = {"symbols": [x("BRKBUSDT", "BRKB"), x("MDTUSDT", "MDT"), x("SPYUSDT", "SPY"), x("XAUUSDT", "XAU", "COMMODITY")]}
    got = crypto.stock_contracts(info, {"BRK-B", "MDT", "XAU"}, {"MDTUSDT"})
    assert got == {"BRKBUSDT": "BRK-B"}


def test_stock_perps_are_separate_tables(sample_dir):
    """Perpetual cổ phiếu không nằm trong bảng crypto mà backtest đọc."""
    from data import io
    perps = set(io.load_prices("stock_perps", include_holdout=True)["symbol"])
    for market in ["crypto_spot", "crypto_futures"]:
        assert not perps & set(io.load_prices(market, include_holdout=True)["symbol"])
    assert not perps & set(io.load_funding(include_holdout=True)["symbol"])


def test_perp_split_adjusted_only_when_contract_jumps():
    k = pd.DataFrame({"date": pd.to_datetime(["2026-07-01", "2026-07-02"]), "close": [400.0, 101.0]})
    s = pd.DataFrame({"date": pd.to_datetime(["2026-07-02"]), "ratio": [4.0]})
    assert [e["ratio"] for e in crypto.perp_split_events(k, "XUSDT", s)] == [4.0]
    assert crypto.perp_split_events(k.assign(close=[100.0, 101.0]), "XUSDT", s) == []
