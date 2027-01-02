"""Trang Cổ phiếu đáng xem xét: trần một mã, số liệu lạ."""
import numpy as np
import pandas as pd

from report import decision, invest


def test_most_skips_losers_and_shrinks_with_volatility():
    got = invest.most(pd.Series([0.2, 1.0, 0.2, np.nan]), pd.Series([False, False, True, False]))
    assert got.round(4).tolist() == [0.05, round(0.01 / (1 / 12 ** 0.5), 4), 0.0, 0.0]


def test_odd_revenue_catches_one_wrong_quarter():
    days = pd.date_range("2025-03-31", periods=7, freq="QE")
    f = pd.concat([pd.DataFrame({"symbol": s, "field": "revenue", "period_end": days, "filed": days + pd.Timedelta(days=30),
                                 "value": v}) for s, v in (("OK", [1.6, 1.7, 1.7, 1.8, 1.8, 1.9, 2.0]),
                                                          ("BAD", [1.6, 1.7, 1.7, 1.8, 1.8, 12.0, 1.9]))])
    assert invest.odd_revenue(f, pd.Timestamp("2026-12-23")) == {"BAD"}


def _market(last_shift=0.0):
    days = pd.bdate_range("2024-01-01", periods=300)
    path = pd.DataFrame({s: 100 * np.exp(np.linspace(0, g, 300)) for s, g in (("GOOD", 0.3), ("DOWN", -0.2), ("DEAD", 0.1))}, index=days)
    path.loc[days[250]:, "DEAD"] = np.nan
    now = pd.DataFrame({"ep": 0.05, "rev_growth": 0.2, "op_margin": 0.3, "fcf_margin": 0.1, "market_cap": 1e11}, index=path.columns)
    return now, now.assign(op_margin=0.25), path


def test_measure_applies_every_gate():
    now, ago, path = _market()
    members = {"GOOD", "DOWN", "DEAD"}
    t = invest.measure(now, ago, path, path, members, set())
    assert t.index.tolist() == ["DOWN", "GOOD"] and t["ok"].tolist() == [False, True]  # DEAD ngừng giao dịch
    assert not t.at["DOWN", "g_trend"] and t.at["DOWN", "g_growth"]
    assert invest.passing(now, ago, path, path, members, {"GOOD"}) == []  # số liệu lạ
    now.loc["GOOD", "ep"] = 1 / 45
    assert invest.passing(now, ago, path, path, members, set()) == []


def test_next_quarter_and_log(tmp_path):
    assert f"{decision.next_quarter('2026-12-23'):%Y-%m-%d}" == "2026-12-31"
    assert f"{decision.next_quarter('2026-12-31'):%Y-%m-%d}" == "2027-03-31"
    d = {"last": pd.Timestamp("2026-12-23"), "weights": pd.Series({"A": 0.6, "B": 0.4}), "table": pd.DataFrame({"close": [1.0, 2.0]}, index=["A", "B"])}
    for _ in range(2):
        decision.log(d, tmp_path / "log.csv")
    assert len(pd.read_csv(tmp_path / "log.csv")) == 2
    decision.log({**d, "last": pd.Timestamp("2026-12-24")}, tmp_path / "log.csv")
    assert len(pd.read_csv(tmp_path / "log.csv")) == 4


def test_reasons_separate_missing_from_bad():
    now, ago, path = _market()
    good = invest.measure(now, ago, path, path, {"GOOD"}, set()).loc["GOOD"]
    assert decision.reasons(good) == (6, 6, "")
    bank = invest.measure(now.assign(op_margin=np.nan), ago, path, path, {"GOOD"}, set()).loc["GOOD"]
    assert decision.reasons(bank) == (5, 5, "chưa đo được: biên lợi nhuận")
    loss = invest.measure(now.assign(ep=-0.04), ago, path, path, {"GOOD"}, set()).loc["GOOD"]
    passed, known, text = decision.reasons(loss)
    assert text == "đang lỗ" and known == 5 and passed == 3  # không nói gì về P/E; lỗ cũng là cờ rủi ro
    odd = invest.measure(now, ago, path, path, {"GOOD"}, {"GOOD"}).loc["GOOD"]
    assert "đang lỗ" not in decision.reasons(odd)[2] and "chưa đo được" in decision.reasons(odd)[2]
    thin = invest.measure(now, now.assign(op_margin=0.4), path, path, {"GOOD"}, set()).loc["GOOD"]
    assert decision.reasons(thin)[2] == "biên lợi nhuận hẹp lại"


def test_odd_revenue_ignores_steady_growth():
    ends = pd.date_range("2024-12-31", periods=8, freq="QE")
    rows = [("SPIKE", v) for v in (2, 2, 2, 2, 2, 12, 2, 2)] + [("RISE", v) for v in (8, 9, 11, 14, 24, 41, 54, 64)]
    f = pd.DataFrame(rows, columns=["symbol", "value"]).assign(field="revenue", period_end=list(ends) * 2)
    f["filed"] = f["period_end"] + pd.Timedelta(days=40)
    assert invest.odd_revenue(f, pd.Timestamp("2026-12-23")) == {"SPIKE"}


def test_crash_2008_unlisted_names_follow_index(monkeypatch):
    days = pd.to_datetime(["2007-10-09", "2008-10-10", "2009-03-09"])
    prices = pd.DataFrame({"date": days, "symbol": "OLD", "adj_close": [100, 60, 80]})
    bench = pd.DataFrame({"date": days, "adj_close": [100, 70, 40]})
    monkeypatch.setattr(decision, "v2", lambda name, *a: prices if name == "prices" else bench)
    out = decision.crash_2008(pd.Series({"OLD": 0.5, "NEW": 0.5}))
    assert np.isclose(out["max_drawdown"], 0.4) and np.isclose(out["return"], -0.4)
    assert out["uncovered_weight"] == 0.5 and "NEW" in out["uncovered"]
