"""DỮ LIỆU GIẢ: họ H, số tính tay."""
import numpy as np
import pandas as pd
import pytest

from alpha import carry
from data.config import load_config
from evaluation import stability
from report import carry as rc

CFG = load_config("data")["universe"]["crypto"]


def fake(rate=0.0003, days=None, price=100.0, coins=("BTCUSDT", "ETHUSDT")):
    days = pd.date_range("2020-01-01", "2020-03-31") if days is None else days
    frame = lambda s: pd.DataFrame({"date": days, "symbol": s, "open": price, "high": price, "low": price,
                                    "close": price, "adj_close": price, "volume": 1e6})
    spot = pd.concat([frame(s) for s in coins], ignore_index=True)
    funding = pd.concat([pd.DataFrame({"date": days, "symbol": s, "funding_rate": rate}) for s in coins])
    return {"spot": spot, "futures": spot.copy(), "funding": funding, "rf": pd.Series(0.0, index=days)}


def data(raw):
    return carry.Data(raw["spot"], raw["futures"], raw["funding"], raw["rf"], CFG)


def test_flat_prices_earn_funding_on_two_thirds():
    out = carry.simulate(data(fake()), carry.VARIANTS["H1"], "2020-01-02", cost=0.0)
    daily = out["equity"].pct_change().iloc[2:]
    np.testing.assert_allclose(daily, 0.0003 / 1.5, rtol=0.05)  # 1 danh nghĩa trên 1,5 vốn
    assert out["on_exchange"].iloc[-1] == pytest.approx(1, abs=0.05) and out.attrs["liquidations"] == 0
    fee = carry.simulate(data(fake()), carry.VARIANTS["H1"], "2020-01-02")
    assert fee["equity"].iloc[0] == pytest.approx(1 - (0.0015 + 0.0010) / 1.5)


def test_filter_uses_past_funding_only():
    raw = fake(rate=0.0)
    days = pd.date_range("2020-01-01", "2020-03-31")
    raw["funding"].loc[raw["funding"]["date"] >= days[30], "funding_rate"] = 0.001
    out = carry.simulate(data(raw), carry.VARIANTS["H2"], "2020-01-02", cost=0.0)
    first = out.index[out["on_exchange"] > 0][0]
    assert first > days[30]  # không mở trước khi thấy funding cao
    late = carry.simulate(data(raw), carry.VARIANTS["H2"], "2020-01-02", cost=0.0, delay=1)
    assert late.index[late["on_exchange"] > 0][0] == first + pd.Timedelta(days=1)


def test_liquidation_and_halted_contract():
    raw = fake(rate=0.0)
    jump = raw["futures"]["date"] == pd.Timestamp("2020-02-03")
    raw["futures"].loc[jump, "high"] = 200.0
    out = carry.simulate(data(raw), carry.VARIANTS["H1"], "2020-01-02", cost=0.0)
    assert out.attrs["liquidations"] == 2 and out["equity"].loc["2020-02-03"] == pytest.approx(1 - 1 / 3, abs=0.02)

    raw = fake(rate=0.001)
    dead = raw["futures"]["date"] >= pd.Timestamp("2020-02-01")
    raw["futures"].loc[dead, ["volume", "close", "high"]] = [0.0, 300.0, 300.0]  # giá đứng sau khi ngừng
    out = carry.simulate(data(raw), carry.VARIANTS["H1"], "2020-01-02", cost=0.0)
    after = out.loc["2020-02-02":]
    assert (after["on_exchange"] == 0).all() and after["equity"].nunique() == 1  # không lỗ giả, không funding giả


def test_gate_locked(tmp_path):
    raw = fake(days=pd.date_range("2020-01-01", "2024-12-22"))
    r = np.random.default_rng(0).normal(0, 0.01, (len(raw["rf"]), 2))
    raw["etf"] = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=raw["rf"].index, columns=["SPY", "IEF"])
    ledger = tmp_path / "experiments.csv"
    table = rc.explore(tmp_path, ledger, raw)
    assert len(table) == 3 and len(table.attrs["picked"]) == 2
    name = table.attrs["picked"][0]
    with pytest.raises(stability.GateError, match="KHOA_CUA2_H"):
        rc.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)
    with pytest.raises(stability.GateError, match="cửa 2"):
        rc.gate("Q3", [name], tmp_path, ledger, raw, tmp_path)
    (tmp_path / rc.LOCK).write_text(f"DUYỆT: thử\n{stability.params_hash(rc.find(name))}", encoding="utf-8")
    assert len(rc.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)) == 1
    with pytest.raises(stability.GateError, match="một lần"):
        rc.gate("Q2", [name], tmp_path, ledger, raw, tmp_path)


def test_by_year_charges_rf_on_weekends():
    days = pd.date_range("2022-01-03", "2023-12-31")
    rf = pd.Series(0.0001, index=days[days.dayofweek < 5])  # rf chỉ có ngày giao dịch
    equity = pd.Series(1.0001 ** np.arange(len(days)), index=days)  # lãi đúng bằng rf mỗi ngày lịch
    years, rest = rc.by_year(equity, rf)
    np.testing.assert_allclose(years, 0, atol=1e-9)
    assert rest == pytest.approx(0, abs=1e-9)
