"""Các phương pháp mới: kiểm trên dữ liệu biết trước đáp án, và kiểm không nhìn trước."""
import numpy as np
import pandas as pd
import pytest

from alpha import timeseries as ts
from evaluation import methods
from portfolio import allocate, core
from report import methods_page

RNG = np.random.default_rng(0)


def fake_returns(n=400, k=12):
    x = RNG.normal(size=(n, 2)) @ RNG.normal(size=(2, k)) * 0.005 + RNG.normal(size=(n, k)) * np.linspace(0.005, 0.03, k)
    return pd.DataFrame(x, columns=[f"S{i}" for i in range(k)])


@pytest.mark.parametrize("method", allocate.METHODS)
def test_allocations_are_long_only_capped_and_full(method):
    w = allocate.weights(method, fake_returns(), 0.15)
    assert abs(w.sum() - 1) < 1e-6 and w.min() >= 0 and w.max() <= 0.15 + 1e-6
    few = allocate.weights(method, fake_returns().iloc[:, :4], 0.10)
    assert abs(few.sum() - 0.40) < 1e-6  # thiếu mã: phần còn lại là tiền mặt


def test_risk_parity_equalizes_risk_and_covariances_are_valid():
    r = fake_returns()
    cov = allocate.covariance(r)
    w = allocate.risk_parity(cov)
    part = w * (cov @ w)
    assert part.max() / part.min() < 1.0001
    for kind in ("sample", "lw", "mp", "pca"):
        c = allocate.covariance(r, kind)
        assert np.linalg.eigvalsh(c).min() > 0 and np.allclose(np.diag(c), r.var(), rtol=0.05 if kind != "lw" else 0.5)


def test_ou_kalman_and_markov_recover_truth():
    x = np.zeros(8000)
    for t in range(1, len(x)):
        x[t] = 0.95 * x[t - 1] + RNG.normal()
    assert abs(ts.ou(x)[0][0] - 13.5) < 3
    assert np.isnan(ts.ou(np.arange(100.0))[0][0])  # đi thẳng: không hồi quy
    line = np.arange(800)[:, None] * 0.001 + RNG.normal(size=(800, 1)) * 0.01
    assert abs(ts.kalman_trend(line)[0] - 0.001) < 2e-4
    state = np.repeat([0, 1, 0, 1], 400)
    r = RNG.normal(size=1600) * np.where(state, 0.03, 0.01)
    p = ts.markov_filter(r, ts.markov_fit(r))
    assert ((p > 0.5) == (state == 0)).mean() > 0.95


def test_filters_do_not_look_ahead():
    r = RNG.normal(size=300) * 0.01
    params = ts.markov_fit(r[:200])
    changed = r.copy()
    changed[250:] = 0.2
    assert np.allclose(ts.markov_filter(r, params)[:250], ts.markov_filter(changed, params)[:250])
    x = np.cumsum(RNG.normal(size=300)) * 0.01 + 4
    y = 1 + 0.5 * x
    moved = y.copy()
    moved[250:] += 1
    assert np.allclose(ts.kalman_hedge(y, x)[1][:250], ts.kalman_hedge(moved, x)[1][:250])


def test_band_enters_exits_and_stops():
    assert ts.band([0, 2.5, 1, -0.1, 0]).tolist() == [0, -1, -1, 0, 0]
    assert ts.band([-2.5, -5, -3, -0.1, -2.5]).tolist() == [1, 0, 0, 0, 1]


def test_simulate_trades_after_signal_and_charges_fee():
    days = pd.bdate_range("2020-01-01", periods=10)
    wide = pd.DataFrame({"A": 0.0}, index=days)
    wide.iloc[3, 0] = 0.5  # cú nhảy ở phiên ngay sau tín hiệu: không được hưởng
    wide.iloc[5, 0] = 0.1
    r = methods.simulate({days[2]: pd.Series({"A": 1.0})}, wide, fee=0.001)
    assert r.index[0] == days[4] and np.isclose((1 + r).prod(), 0.999 * 1.1)


def test_core_keeps_one_ticker_per_company():
    caps = core.one_per_company(pd.Series({"GOOGL": 6.0, "GOOG": 5.0, "A": 4.0, "B": np.nan}), {"GOOGL": 1, "GOOG": 1})
    assert caps.index.tolist() == ["GOOGL", "A"]
    w = core.blend(pd.Series({"X": 0.6, "Y": 0.4}), ["Y", "Z"], 0.3)
    assert np.isclose(w.sum(), 1) and np.isclose(w["Z"], 0.03)


def test_verdicts_follow_registered_rule():
    base = {"window": ["tìm", "kiểm"] * 2, "model": ["equal"] * 2 + ["hrp"] * 2, "max_drawdown": [0.2, 0.3, 0.2, 0.3]}
    good = pd.DataFrame({**base, "sharpe": [0.5, 0.5, 0.6, 0.6]})
    half = pd.DataFrame({**base, "sharpe": [0.5, 0.5, 0.6, 0.4]})
    real = {n: pd.read_csv(methods.ROOT / "report" / f"methods_{n}.csv") for n in ("N1", "N2", "N3", "N4", "N5", "N6")}
    for table, want in ((good, True), (half, False)):
        rest = real["N3"][~real["N3"]["model"].isin(["equal", "hrp"])]
        assert methods_page.judge({**real, "N3": pd.concat([table, rest])})["N3"]["hrp"] is want
