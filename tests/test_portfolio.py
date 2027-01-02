"""Giới hạn phải đạt với cả ba cách xây danh mục trên nhiều dữ liệu GIẢ, kể cả khi không khả thi."""
import numpy as np
import pandas as pd
import pytest

from data.config import load_config
from portfolio.construct import METHODS, build_weights, cap_weights, select
from risk.limits import check_limits
from tests.test_lookahead import assert_no_lookahead

CFG = {"strategy": load_config("strategy"), "risk": load_config("risk")}
DAYS = pd.bdate_range("2022-01-03", "2023-12-29")
DATES = pd.date_range("2022-12-31", "2023-09-30", freq="QE")


def fake(seed, n=40, beta=(0.6, 1.4), sectors=4, days=DAYS):
    """Mã S00.. với beta cho trước so với mốc; điểm ngẫu nhiên mỗi ngày tín hiệu."""
    rng = np.random.default_rng(seed)
    bench = rng.normal(0.0003, 0.01, len(days))
    names = [f"S{i:02d}" for i in range(n)]
    loads = rng.uniform(*beta, n)
    frames = [pd.DataFrame({"date": days, "symbol": s,
                            "adj_close": 100 * np.cumprod(1 + b * bench + rng.normal(0, 0.008, len(days)))})
              for s, b in zip(names, loads)]
    benchmark = pd.DataFrame({"date": days, "symbol": "IDX", "adj_close": 100 * np.cumprod(1 + bench)})
    scores = pd.DataFrame([(d, s, rng.normal()) for d in DATES for s in names],
                          columns=["signal_date", "symbol", "score"])
    sector = {s: f"G{rng.integers(sectors)}" for s in names}
    return scores, pd.concat(frames, ignore_index=True), benchmark, sector


def run_stocks(method, data, **kw):
    scores, prices, benchmark, sector = data
    return build_weights(scores, prices, "stocks", method, sectors=sector, benchmark=benchmark, config=CFG, **kw)


def assert_hard_limits(weights, sector, max_weight, max_sector=None):
    assert (weights["weight"] >= 0).all()
    for _, g in weights.groupby("signal_date"):
        assert g["weight"].sum() <= 1 + 1e-9
        assert g["weight"].max() <= max_weight + 1e-6
        if max_sector:
            assert g.groupby(g["symbol"].map(sector))["weight"].sum().max() <= max_sector + 1e-6


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stocks_limits(method, seed):
    data = fake(seed)
    w, log = run_stocks(method, data)
    assert list(w.columns) == ["signal_date", "symbol", "weight"]
    assert_hard_limits(w, data[3], 0.10, 0.30)
    assert not (log["level"] == "violation").any(), log
    assert (w.groupby("signal_date").size() <= 15).all()
    assert (w.groupby("signal_date")["weight"].sum() > 0.99).all()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("beta,sectors", [((0.1, 0.4), 4), ((1.8, 2.4), 4), ((0.9, 1.1), 2), ((0.9, 1.1), 1)])
def test_stocks_infeasible(method, beta, sectors):
    data = fake(3, beta=beta, sectors=sectors)
    w, log = run_stocks(method, data)
    assert_hard_limits(w, data[3], 0.10, 0.30)
    violations = log[log["level"] == "violation"]["message"]
    if beta[1] < 0.8:  # không thể đạt beta tối thiểu: giữ danh mục và báo rõ
        assert violations.str.startswith("beta_min").sum() == len(DATES)
    elif beta[0] > 1.2:  # giảm tỷ trọng, giữ tiền mặt
        assert violations.empty and (w.groupby("signal_date")["weight"].sum() < 0.8).all()
    else:  # ít ngành: trần ngành buộc giữ tiền mặt
        assert (w.groupby("signal_date")["weight"].sum() <= 0.3 * sectors + 1e-6).all()
    if method == "optimize" and (beta != (0.9, 1.1) or sectors < 4):
        assert log["message"].str.contains("không khả thi").any()


def test_select_buffer_and_sector_replacement():
    ranked = [f"S{i}" for i in range(10)]
    assert select(ranked, {"S4", "S8"}, 3, buffer_rank=5) == ["S4", "S0", "S1"]
    sectors = {s: "x" for s in ranked[:4]}
    assert select(ranked, set(), 4, sectors=sectors, max_per_sector=2) == ["S0", "S1", "S4", "S5"]


def test_cap_weights_redistributes():
    w = cap_weights(pd.Series([8.0, 1, 1], index=list("abc")), 1.0, 0.5)
    np.testing.assert_allclose(w, [0.5, 0.25, 0.25])
    w = cap_weights(pd.Series(1.0, index=list("abcd")), 1.0, 0.5, {"a": 1, "b": 1, "c": 1, "d": 2}, 0.3)
    np.testing.assert_allclose(w, [0.1, 0.1, 0.1, 0.3])


def test_holdings_buffer_carried():
    data = fake(0, beta=(0.9, 1.1), sectors=10)
    held = data[0].query("signal_date == @DATES[0]").sort_values("score", ascending=False)["symbol"].iloc[20]
    assert held not in set(run_stocks("equal", data)[0].query("signal_date == @DATES[0]")["symbol"])
    w, _ = run_stocks("equal", data, holdings=[held])
    assert held in set(w.query("signal_date == @DATES[0]")["symbol"])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [1, 3, 8])
def test_crypto_limits_and_cash(method, n):
    days = pd.date_range("2022-01-01", "2023-12-31")
    scores, prices, _, _ = fake(n, n=n, beta=(3, 6), days=days)  # biến động cao để chạm biến động mục tiêu
    w, log = build_weights(scores, prices, "crypto_spot", method, config=CFG,
                           signal_dates=[*DATES, "2023-10-31"])
    assert_hard_limits(w, None, 0.20)
    assert not (log["level"] == "violation").any(), log
    assert w.iloc[-1][["symbol", "weight"]].tolist() == ["CASH", 0.0]
    for _, g in w.groupby("signal_date"):
        assert (g["weight"] > 0).sum() <= 5 and g["weight"].sum() <= min(n, 5) * 0.2 + 1e-9


@pytest.mark.parametrize("method", METHODS)
def test_no_lookahead(method):
    scores, prices, benchmark, sector = fake(5)

    def fn(scores, prices, benchmark):
        return run_stocks(method, (scores, prices, benchmark, sector))[0]

    cutoffs = [DATES[1], DATES[1] + pd.Timedelta(days=20), DATES[2], "2022-06-30"]
    assert_no_lookahead(fn, {"scores": scores, "prices": prices, "benchmark": benchmark}, cutoffs)


def test_weights_run_in_engine():
    from engine.backtest import run_backtest
    data = fake(0)
    w, _ = run_stocks("optimize", data)
    prices = data[1].assign(open=data[1]["adj_close"], high=data[1]["adj_close"], low=data[1]["adj_close"],
                            close=data[1]["adj_close"], volume=1e6)
    r = run_backtest(w, prices, load_config("costs"))
    assert (r.equity["gross_exposure"].iloc[-1] > 0.9) and not (r.trades["status"] == "rejected").any()


def test_bad_arguments():
    scores, prices, benchmark, sector = fake(0)
    with pytest.raises(ValueError):
        build_weights(scores, prices, "stocks", "equal")
    with pytest.raises(ValueError):
        build_weights(scores, prices, "stocks", "nope", sectors=sector, benchmark=benchmark)
    assert check_limits({}, "crypto_spot", CFG["risk"]["limits"]) == []
