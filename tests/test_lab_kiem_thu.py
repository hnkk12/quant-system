"""Test bộ mô phỏng độc lập L4: ngày nộp, chia tách, trễ giao dịch, phí, trần, bản nhanh khớp bản chậm, SPA."""
import numpy as np
import pandas as pd
import pytest

from lab.kiem_thu import Panel, capped, load_panel, schedule, shares_asof, simulate_fast, simulate_slow, top_weights
from lab.kiem_thu_co_may import spa

DAYS = pd.bdate_range("2020-01-01", periods=200)


def panel(adj, **kw):
    adj = np.asarray(adj, float)
    T, N = adj.shape
    base = dict(dates=DAYS[:T], symbols=np.array([f"M{i}" for i in range(N)]), close=adj, adj=adj, shares=np.ones((T, N)),
                age=np.zeros((T, N)), member=np.ones((T, N), bool), issuer=np.arange(N), sector=np.array([""] * N),
                spx=np.ones(T), rf=np.zeros(T))
    return Panel(**{**base, **kw})


def test_shares_known_only_after_filing_and_scaled_by_later_splits():
    f = pd.DataFrame({"period_end": pd.to_datetime(["2020-01-10", "2020-03-31"]), "filed": pd.to_datetime(["2020-02-03", "2020-05-01"]),
                      "value": [100.0, 210.0]})
    s = pd.DataFrame({"date": pd.to_datetime(["2020-03-02"]), "ratio": [2.0]})
    v, age = shares_asof(f, s, DAYS)
    v = pd.Series(v, DAYS)
    assert np.isnan(v["2020-02-03"]) and v["2020-02-04"] == 200  # nộp ngày t thì t+1 mới dùng; quy về sau tách 2:1
    assert v["2020-05-01"] == 200 and v["2020-05-04"] == 210


def test_late_filing_for_old_period_does_not_override():
    f = pd.DataFrame({"period_end": pd.to_datetime(["2020-03-31", "2019-12-31"]), "filed": pd.to_datetime(["2020-04-10", "2020-05-01"]), "value": [5.0, 1.0]})
    v, _ = shares_asof(f, pd.DataFrame({"date": pd.to_datetime([]), "ratio": []}), DAYS)
    assert v[-1] == 5


def test_return_starts_the_session_after_execution():
    adj = np.ones((10, 2))
    adj[4:, 0] = 2.0  # nhảy ở phiên 4
    p = panel(adj)
    w = np.array([[[1.0, 0.0]]])
    for signal, final in ((2, 2.0), (3, 1.0)):  # tín hiệu phiên 3 khớp ở close phiên 4: không được hưởng cú nhảy
        assert simulate_fast(p, [signal], w, [0], lag=1)[0][-1, 0, 0] == pytest.approx(final)


def test_fast_matches_slow_with_fees_cash_and_dead_symbol():
    rng = np.random.default_rng(0)
    adj = np.cumprod(1 + rng.normal(0.0005, 0.02, (200, 6)), 0)
    adj[120:, 2] = adj[119, 2]  # ngừng giao dịch, giữ giá cuối
    p = panel(adj)
    rows = np.array([5, 60, 115, 170])
    W = rng.dirichlet(np.ones(6), (4, 3)) * np.array([1.0, 0.7, 1.0])[None, :, None]
    nav, dates = simulate_fast(p, rows, W, [0, 10, 50], lag=2)
    for k in range(3):
        for j, bps in enumerate((0, 10, 50)):
            slow = simulate_slow(p, {p.dates[r]: pd.Series(W[i, k], p.symbols) for i, r in enumerate(rows)}, bps, lag=2)
            assert np.allclose(slow.to_numpy() / slow.iloc[0], nav[:, k, j], rtol=1e-10)


def test_cap_and_one_symbol_per_company():
    w = capped([50, 30, 10, 5, 5], 0.3)
    assert w.max() <= 0.3 + 1e-9 and w.sum() == pytest.approx(1) and w[2] == pytest.approx(0.2)
    assert np.allclose(capped([5, 1], 0.1), 0.5)
    p = panel(np.ones((3, 4)) * [4, 3, 2, 1], issuer=np.array([7, 7, 1, 2]))
    assert np.array_equal(np.isfinite(p.cap[0]), [True, False, True, True])
    assert np.count_nonzero(top_weights(p.cap[0], 2, None)) == 2


def test_schedule_skips_unfinished_last_month_and_shifts():
    rows = schedule(DAYS, 1)
    assert DAYS[rows[0]] == pd.Timestamp("2020-01-31") and rows[-1] < len(DAYS) - 1
    assert np.array_equal(schedule(DAYS, 1, 3)[:3], rows[:3] + 3)


def test_holdout_is_refused():
    with pytest.raises(ValueError):
        load_panel(max_date="2024-12-24")


def test_spa_finds_real_edge_and_ignores_noise():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.01, (1500, 20))
    assert spa(noise, count=1000)["p_spa_c"] > 0.05
    noise[:, 4] += 0.0015
    assert spa(noise, count=1000)["p_spa_c"] < 0.01


def test_dot2_block_cloud_and_cutoff():
    from lab import kiem_thu_dot2 as D
    x = np.random.default_rng(0).normal(0.001, 0.01, 3000)
    a = D.cloud(x, np.random.default_rng(1), sims=4000)
    assert np.isclose(a.mean(), 1)
    # độ rộng 12 tháng xấp xỉ căn thời gian khi lãi độc lập
    assert np.isclose(np.log(a).std(), 0.01 * 252 ** 0.5, rtol=0.1)
    assert D.french(D.V2 / "F-F_Research_Data_Factors_daily_CSV.zip", digits=8).index.max() < pd.Timestamp("2024-12-24")
