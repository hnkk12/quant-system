"""DỮ LIỆU GIẢ: họ G."""
import numpy as np
import pandas as pd
import pytest

from alpha import factor
from evaluation import stability
from report import factor as rf_factor

TEXT = """header
  Average Value Weighted Returns -- Daily
,SMALL LoBM,BIG LoBM,BIG HiBM
19630701,  1.00,  2.00,  3.00
19630702, -99.99,  0.00, -1.00

  Average Equal Weighted Returns -- Daily
,SMALL LoBM,BIG LoBM,BIG HiBM
19630701,  9.00,  9.00,  9.00
"""


def fake(end="2023-12-29", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1980-01-01", end)
    r = lambda n: rng.normal(0.0004, 0.01, (len(days), n))
    baskets = pd.DataFrame(r(4), index=days, columns=list(factor.BASKETS))
    factors = pd.DataFrame({"date": days, "mkt_rf": r(1)[:, 0], "rf": 0.0001})
    etf = pd.DataFrame(100 * np.exp(np.cumsum(r(2), axis=0)), index=days, columns=["SPY", "IEF"])
    etf.loc[:"1991-10-27", "IEF"] = np.nan
    return {"baskets": baskets, "factors": factors, "etf": etf}


def test_parse_first_block_only():
    s = factor.parse(TEXT, "BIG HiBM")
    assert s.tolist() == [0.03, -0.01] and len(s) == 2
    assert np.isnan(factor.parse(TEXT, "SMALL LoBM").iloc[1])


def test_weights_and_drag():
    raw = fake("2014-12-31")
    market = rf_factor.Market("Q1", factor.variants()["G1"], raw)
    for code, params in factor.variants().items():
        w = market.weights(params)
        assert np.allclose(w.sum(axis=1), 1) and (w >= 0).all().all()
        assert w.index.month.isin([3, 6, 9, 12]).all()
    assert factor.drag("momentum") > factor.drag("value") > factor.drag("market") > factor.drag("bond") == 0
    assert factor.drag("value", 2) == pytest.approx(2 * factor.drag("value"))
    assert factor.drag("value") * 252 == pytest.approx(0.0035)
    g4 = market.weights(factor.variants()["G4"])
    cut = g4.index[20]
    changed = dict(raw, baskets=raw["baskets"].where(raw["baskets"].index.to_series() <= cut, 0.5, axis=0))
    other = rf_factor.Market("Q1", factor.variants()["G4"], changed).weights(factor.variants()["G4"])
    pd.testing.assert_frame_equal(g4.loc[:cut], other.loc[:cut])


def test_explore_and_gate_locked(tmp_path):
    raw = fake()
    ledger = tmp_path / "experiments.csv"
    table = rf_factor.explore(tmp_path, ledger, raw)
    assert len(table) == 4 and (pd.read_csv(ledger)["stage"] == "Q1").sum() == 4
    assert len(table.attrs["picked"]) == 2 and table["n_trials"].eq(4).all()
    name = table.attrs["picked"][0]
    params = rf_factor.find(name)[1]
    (tmp_path / "KHOA_CUA2.md").write_text(f"DUYỆT: vòng 1\n{stability.params_hash(params)}", encoding="utf-8")
    with pytest.raises(stability.GateError, match="KHOA_CUA2_G"):  # duyệt của vòng 1 không dùng được
        rf_factor.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
    (tmp_path / "KHOA_CUA2_G.md").write_text(f"DUYỆT: thử\n{stability.params_hash(params)}", encoding="utf-8")
    out = rf_factor.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
    assert len(out) == 1 and pd.Timestamp(out["end"].iloc[0]) <= pd.Timestamp("2019-12-31")
    with pytest.raises(stability.GateError, match="một lần"):
        rf_factor.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
