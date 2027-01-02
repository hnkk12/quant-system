"""DỮ LIỆU GIẢ: họ I."""
import numpy as np
import pandas as pd
import pytest

from alpha import events
from evaluation import stability
from report import events as rep
from tests.sample import _prices

SYMBOLS = [f"FAKE{i:02d}" for i in range(60)]


def fake():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2012-01-02", "2019-12-31")
    quarters = pd.date_range("2012-03-31", "2019-09-30", freq="QE")
    ann = pd.DataFrame([(s, q + pd.Timedelta(days=int(rng.integers(20, 45)))) for s in SYMBOLS for q in quarters],
                       columns=["symbol", "filed"])
    eps = pd.DataFrame([(s, q, q + pd.Timedelta(days=45), rng.normal(1, 0.3)) for s in SYMBOLS for q in quarters],
                       columns=["symbol", "period_end", "filed", "eps"])
    return {"prices": _prices(rng, SYMBOLS, days), "benchmark": _prices(rng, ["^SP500TR"], days),
            "membership": pd.DataFrame({"symbol": SYMBOLS, "start_date": days[0], "end_date": pd.NaT,
                                        "sector": [f"g{i % 5}" for i in range(60)]}),
            "splits": pd.DataFrame(columns=["date", "symbol", "ratio"]), "eps": eps, "announcements": ann,
            "factors": pd.DataFrame({"date": days, "rf": 0.00005})}


def test_weights_rules_and_no_lookahead():
    raw = fake()
    dates = events.fridays(pd.DatetimeIndex(raw["benchmark"]["date"]))[100:200]
    build = lambda r: events.table(r["membership"], r["prices"], r["benchmark"], r["splits"], r["eps"],
                                   r["announcements"], dates)
    f = build(raw)
    for params in events.VARIANTS.values():
        w = events.weights(f, params)
        totals = w.groupby("signal_date")["weight"].sum()
        assert totals.max() <= 1 + 1e-9 and w[w["symbol"] != "CASH"]["weight"].eq(1 / 50).all()
        assert (events.scores(f, params).merge(f, on=["date", "symbol"])["days_since_ann"] <= 60).all()
        sectors = w.merge(raw["membership"][["symbol", "sector"]], on="symbol")
        assert sectors.groupby(["signal_date", "sector"])["weight"].sum().max() <= 0.3 + 1e-9
    cut = dates[50]
    changed = {**raw, "prices": raw["prices"].assign(adj_close=raw["prices"]["adj_close"].where(
        raw["prices"]["date"] <= cut, 1.0)), "eps": raw["eps"].assign(eps=raw["eps"]["eps"].where(
            raw["eps"]["filed"] < cut, 99.0))}
    g = build(changed)
    pd.testing.assert_frame_equal(f[f["date"] <= cut], g[g["date"] <= cut])


def test_gates(tmp_path):
    raw = fake()
    ledger = tmp_path / "experiments.csv"
    table = rep.explore(tmp_path, ledger, raw)
    assert len(table) == 2 and table["sharpe"].notna().all() and "vu_tru_bench_sharpe" in table
    params = events.VARIANTS["I1"]
    name = rep.name_of(params)
    with pytest.raises(stability.GateError, match="KHOA_CUA2_I"):
        rep.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
    (tmp_path / "KHOA_CUA2_I.md").write_text(f"DUYỆT: thử\n{stability.params_hash(params)}", encoding="utf-8")
    out = rep.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
    assert out["cagr_truoc_phi"].iloc[0] > out["cagr"].iloc[0]
    assert len(out) == 1 and out["verdict"].iloc[0] in ("trượt", "ổn định", "qua kiểm, chưa đạt ổn định")
    with pytest.raises(stability.GateError, match="một lần"):
        rep.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
