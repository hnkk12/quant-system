"""DỮ LIỆU GIẢ: backtest vector hóa, họ B-E, ba cửa tự chặn."""
import numpy as np
import pandas as pd
import pytest

from alpha import multi, multi_ml
from evaluation import stability
from portfolio import vector
from report import quant

NAMES = ["SPY", "IEF", "AAA", "BBB", "UUP", "SHY"]


def fake(end="2023-12-29", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2000-01-03", end)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (len(days), len(NAMES))), axis=0))
    etf = pd.DataFrame(close, index=days, columns=NAMES).stack().rename("adj_close")
    etf = etf.rename_axis(["date", "symbol"]).reset_index()
    macro = pd.concat([pd.DataFrame({"date": days, "series": s, "value": rng.normal(2, 1, len(days)),
                                     "available": days + pd.offsets.BDay(1)}) for s in multi_ml.MACRO])
    return {"etf": etf, "macro": macro, "factors": pd.DataFrame({"date": days, "rf": 0.0001})}


def test_vector_by_hand():
    days = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"A": [10.0, 10.0, 11.0, 12.1]}, index=days)
    rf = pd.Series(0.0, index=days)
    weights = pd.DataFrame({"A": [0.5]}, index=days[:1])
    equity, _ = vector.run(weights, prices, rf, rate=0.01, delay=1)
    assert equity.index[0] == days[1]  # khớp ở close phiên sau tín hiệu
    np.testing.assert_allclose(equity, [0.995, 0.995 * 1.05, 0.995 * (0.5 * 1.21 + 0.5)])
    with pytest.raises(ValueError):
        vector.run(weights * 3, prices, rf, 0.0)


@pytest.mark.parametrize("family", ["B", "C", "E"])
def test_weights_no_lookahead_and_no_leverage(family):
    raw = fake("2019-12-31")
    params = quant.grids()[family][0]
    full = quant.Market("Q2", family, raw).weights(params)
    cut = pd.Timestamp("2017-12-29")
    changed = {**raw, "etf": raw["etf"].assign(adj_close=raw["etf"]["adj_close"].where(
        raw["etf"]["date"] <= cut, raw["etf"]["adj_close"] * 2)),
        "macro": raw["macro"].assign(value=raw["macro"]["value"].where(raw["macro"]["available"] <= cut, 99.0))}
    other = quant.Market("Q2", family, changed).weights(params)
    pd.testing.assert_frame_equal(full[full.index <= cut], other[other.index <= cut])
    assert (full >= 0).all().all() and (full.sum(axis=1) <= 1 + 1e-9).all() and (full.sum(axis=1) > 0).any()


def test_equal_risk():
    cov = pd.DataFrame([[0.04, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.01]])
    w = multi.equal_risk(cov)
    contribution = w * (cov @ w)
    assert contribution.std() / contribution.mean() < 1e-3 and w.sum() == pytest.approx(1)


def test_crypto_weights():
    rng = np.random.default_rng(1)
    days = pd.date_range("2018-01-01", "2020-12-31")
    coins = ["BTCUSDT", "AUSDT", "BUSDT"]
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.002, 0.05, (len(days), 3)), axis=0)),
                          index=days, columns=coins)
    panel = multi.Panel(prices, pd.Series(0.0, index=days), 365)
    params = {"top_n": 5, "lookbacks": (30, 90), "target_vol": 0.2, "vol_window": 30}
    w = multi.crypto_weights(panel, days[::7][20:], params, {d: coins for d in days})
    assert (w >= 0).all().all() and w.max().max() <= 0.2 + 1e-9 and (w.sum(axis=1) > 0).any()


def test_neighbors_and_names():
    grid = multi.grids()["B"]
    near = multi.neighbors(grid[1], grid)
    assert near and all(sum(n[k] != grid[1][k] for k in n) == 1 for n in near)
    names = [quant.variant_name(f, p) for f, g in quant.grids().items() for p in g]
    assert len(names) == len(set(names))


def test_windows_refuse_holdout():
    for gate, spans in stability.GATES.items():
        for market in spans:
            assert stability.window(gate, market)[1] < pd.Timestamp("2024-12-24")
    with pytest.raises(stability.GateError):
        stability.check_dates(pd.to_datetime(["2024-12-24"]), "Q3")
    with pytest.raises(stability.GateError):
        stability.window("Q3", "crypto")
    raw = fake("2025-06-30")
    assert quant.Market("Q3", "B", raw).panel.prices.index.max() <= pd.Timestamp("2024-12-23")


def test_gates_run_once(tmp_path):
    raw = fake()
    grid = {"B": [{"lookbacks": lb, "sizing": s, "vol_window": 60, "universe": "tat_ca"}
                  for lb in ((3, 6), (12,)) for s in ("equal", 0.1)]}
    ledger = tmp_path / "experiments.csv"
    table = quant.explore(("B",), tmp_path, ledger, raw, grid, top=2)["B"]
    assert len(table) == 4 and (pd.read_csv(ledger)["stage"] == "Q1").sum() == 4
    assert 1 <= len(table.attrs["picked"]) <= 2
    name, params = table.attrs["picked"][0], grid["B"][0]
    name = quant.variant_name("B", params)
    run = lambda: quant.gate("Q2", [name], tmp_path, ledger, raw, grid, tmp_path)
    with pytest.raises(stability.GateError, match="chưa có"):
        run()
    lock = tmp_path / "KHOA_CUA2.md"
    lock.write_text(f"{name} {stability.params_hash(params)}\n", encoding="utf-8")
    with pytest.raises(stability.GateError, match="DUYỆT"):
        run()
    lock.write_text(f"DUYỆT: thử\n{name} {stability.params_hash(params)}\n", encoding="utf-8")
    assert len(run()) == 1
    with pytest.raises(stability.GateError, match="một lần"):
        run()
    with pytest.raises(stability.GateError, match="không có trong"):
        quant.gate("Q2", [quant.variant_name("B", grid["B"][1])], tmp_path, ledger, raw, grid, tmp_path)


def test_criteria_bench_against_itself():
    days = pd.bdate_range("2000-01-03", "2009-12-31")
    rng = np.random.default_rng(0)
    bench = pd.Series(np.cumprod(1 + rng.normal(0.0002, 0.01, len(days))), index=days)
    better = bench * np.exp(np.arange(len(days)) * 0.0005)
    rf = pd.Series(0.0, index=days)
    three = lambda e: {"base": e, "cost2x": e, "delay5": e}
    good = stability.criteria(three(better), three(bench), rf, 252, [better], [better], [0.1, 0.2])
    assert good["m1"] and good["rolling"] == 1.0 and good["m3"] and good["m4"] and not good["uncertain"]
    same = stability.criteria(three(bench), three(bench), rf, 252, [bench], [bench], [0.1, 0.2])
    assert not same["m1"] and same["rolling"] == 0.0 and same["uncertain"] and not same["stable"]


def test_delisting_haircut():
    days = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"A": [10.0, 10, 10, 10, np.nan, np.nan], "B": 10.0}, index=days)
    rf = pd.Series(0.0, index=days)
    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=days[:1])
    for h, end in ((0.5, 0.75), (1.0, 0.5)):
        events = []
        equity, _ = vector.run(weights, prices, rf, 0.0, haircut=h, events=events)
        assert equity.iloc[-1] == pytest.approx(end) and equity.iloc[1] == 1.0
        assert events == [("A", days[3])]
    late = pd.DataFrame({"A": [0.5]}, index=days[4:5])
    assert vector.run(late, prices, rf, 0.0, haircut=1.0)[0].iloc[-1] == 1.0


def test_cagr_at_vol_and_verdict():
    days = pd.bdate_range("2000-01-03", "2004-12-31")
    r = np.random.default_rng(0).normal(0.0004, 0.005, len(days))
    low, high = (pd.Series(np.cumprod(1 + k * r), index=days) for k in (1, 2))
    rf = pd.Series(0.0, index=days)
    assert stability.cagr_at_vol(high, high, rf, 252) == pytest.approx(stability.cagr(high), abs=1e-3)
    assert stability.cagr_at_vol(low, high, rf, 252) < stability.cagr(high)  # vay phải trả thêm 1%
    s = {f"m{i}": True for i in range(1, 6)} | {"stable": False, "m5": False}
    assert stability.verdict(s) == "qua kiểm, chưa đạt ổn định"
    assert stability.verdict(s | {"m2": False}) == "trượt"


def test_gate_extras_crypto(tmp_path):
    rng = np.random.default_rng(1)
    days = pd.date_range("2018-01-01", "2024-12-22")
    coins = ["BTCUSDT", "AAAUSDT", "BBBUSDT"]
    spot = pd.concat([pd.DataFrame({"date": days, "symbol": s, "volume": 1e9,
                                    "close": 100 * np.exp(np.cumsum(rng.normal(0.002, 0.04, len(days))))})
                      for s in coins]).assign(adj_close=lambda d: d["close"])
    spot = spot[~((spot["symbol"] == "AAAUSDT") & (spot["date"] > "2023-03-01"))]
    raw = {"spot": spot, "factors": pd.DataFrame({"date": days, "rf": 0.0001})}
    market = quant.Market("Q2", "D", raw)
    params = quant.grids()["D"][0]
    curves, _ = market.curves(market.weights(params))
    bench, _ = market.curves(market.bench)
    out = quant.extras(market, params, curves, bench, raw)
    assert out["cagr_mat100%"] <= out["cagr_mat50%"] and out["ngung_giao_dich"] >= 0


@pytest.mark.parametrize("family", ["C", "E"])
def test_gate_runs_family(family, tmp_path):
    raw = fake()
    grid = {family: quant.grids()[family][:2]}
    ledger = tmp_path / "experiments.csv"
    quant.explore((family,), tmp_path, ledger, raw, grid, top=1)
    params = grid[family][0]
    name = quant.variant_name(family, params)
    (tmp_path / "KHOA_CUA2.md").write_text(f"DUYỆT: thử\n{stability.params_hash(params)}\n", encoding="utf-8")
    table = quant.gate("Q2", [name], tmp_path, ledger, raw, grid, tmp_path)
    row = table.iloc[0]
    assert row["verdict"] in ("trượt", "ổn định", "qua kiểm, chưa đạt ổn định")
    assert np.isfinite([row["static_sharpe"], row["cagr_bench_vol"], row["near_median_sharpe"]]).all()
