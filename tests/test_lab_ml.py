"""L2: chỗ dễ sai nhất là lệch ngày, nhìn trước, khoảng trống giữa học và test, phí và độ nghiêng."""
import numpy as np
import pandas as pd
import pytest

from evaluation import methods as m
from lab import ml as hs
from lab import ml_danh_gia as dg
from portfolio import core

DAYS = pd.bdate_range("2010-01-01", periods=600)
NAMES = [f"S{i:02d}" for i in range(60)]


def market(seed=0):
    r = np.random.default_rng(seed).normal(0, 0.02, (len(DAYS), len(NAMES)))
    return pd.DataFrame(np.exp(r.cumsum(0)) * 50, DAYS, NAMES)


def long(adj):
    p = adj.rename_axis("date").reset_index().melt("date", var_name="symbol", value_name="adj_close").dropna()
    return p.assign(close=p["adj_close"], high=p["adj_close"] * 1.01, low=p["adj_close"] * 0.99, volume=1e6)


MEMBERS = pd.DataFrame({"symbol": NAMES, "start_date": DAYS[0], "end_date": pd.NaT, "sector": ["A", "B"] * 30})


def test_forward_starts_next_close_and_keeps_delisted():
    adj = market()
    adj.iloc[310:, 0] = np.nan
    filled, last = adj.ffill(), pd.Series(len(adj) - 1 - adj.notna().to_numpy()[::-1].argmax(0), adj.columns)
    ret, gone, end = hs.forward(adj, filled, last, 300, NAMES, 21)
    assert ret["S01"] == pytest.approx(adj.iloc[322, 1] / adj.iloc[301, 1] - 1)
    assert ret["S00"] == pytest.approx(adj.iloc[309, 0] / adj.iloc[301, 0] - 1)
    assert gone["S00"] == 1 and gone["S01"] == 0 and end == DAYS[322]
    assert hs.forward(adj, filled, last, 590, NAMES, 21)[0].isna().all()


def test_sequences_ignore_future_and_non_members():
    adj = market()
    a = hs.sequences(long(adj), adj, MEMBERS)
    other = adj.copy()
    other.iloc[401:] *= np.random.default_rng(1).uniform(0.5, 2, (len(adj) - 401, len(NAMES)))
    np.testing.assert_array_equal(a[:401], hs.sequences(long(other), other, MEMBERS)[:401])
    # mã chưa vào chỉ số không làm đổi thứ hạng của thành viên
    late = MEMBERS.copy()
    late.loc[late["symbol"] == "S59", "start_date"] = DAYS[500]
    wild = adj.copy()
    wild["S59"] = wild["S59"] * np.linspace(1, 50, len(adj))
    b, c = hs.sequences(long(adj), adj, late), hs.sequences(long(wild), wild, late)
    np.testing.assert_array_equal(b[:499, :59], c[:499, :59])


def panel():
    days = pd.date_range("2006-01-31", "2014-11-30", freq="ME")
    d = pd.DataFrame([(a, s) for a in days for s in NAMES], columns=["date", "symbol"])
    rng = np.random.default_rng(0)
    d["sector"] = "A"
    for k, h in hs.HORIZONS.items():
        d[f"fwd{k}"], d[f"end{k}"] = rng.normal(0, 0.1, len(d)), d["date"] + pd.offsets.BDay(h + 1)
    return hs.add_labels(d)


def test_folds_leave_gap():
    d = panel()
    seen = []
    for y, train, inner, val, test in hs.folds(d, range(2011, 2015)):
        first = d.loc[test, "date"].min()
        assert first == pd.Timestamp(f"{y - 1}-12-31") and d.loc[test, "date"].max() == pd.Timestamp(f"{y}-11-30")
        assert d.loc[train, "end3"].max() <= first
        assert d.loc[inner, "end3"].max() <= d.loc[val, "date"].min()
        assert d.loc[val, "date"].nunique() == hs.VAL_MONTHS and not (val & test).any() and not (inner & val).any()
        seen.append(test)
    assert sum(s.astype(int) for s in seen).max() == 1


def test_fake_worlds():
    d = panel()
    signal = pd.Series(np.random.default_rng(3).normal(size=len(d)), d.index).groupby(d["date"]).transform(hs.centered_rank)
    table = d[["date", "symbol"]].assign(p1=signal, p3=signal)
    planted = dg.ic(table, hs.fake(d, "cai", 1, signal, ic=0.3), 1)
    assert 0.25 < planted.mean() < 0.35
    mixed = hs.fake(d, "xao", 1)
    assert abs(dg.ic(table, mixed, 1).mean()) < 0.04
    a, b = d.groupby("date")["fwd1"], mixed.groupby("date")["fwd1"]
    np.testing.assert_allclose(a.sum(), b.sum())


def small_core():
    c = dg.Core.__new__(dg.Core)
    c.wide = market().pct_change()
    c.caps = {DAYS[i]: pd.Series(np.linspace(100, 10, 60), NAMES) for i in (300, 363, 426)}
    return c


def test_tilt_zero_is_core_and_double_half():
    c, day = small_core(), DAYS[300]
    s = pd.Series(np.arange(60.0), NAMES)
    pd.testing.assert_series_equal(c.weights(day, s, k=0.0), core.weights(c.caps[day]))
    assert (c.weights(day, s * np.nan) == c.weights(day)).all()
    w, base = c.weights(day, s, limit=1.0), c.weights(day, limit=1.0)
    lift = w / base
    assert lift.idxmax() == "S49" and lift.idxmin() == "S00" and lift.max() / lift.min() == pytest.approx(4.0)
    assert w.sum() == pytest.approx(1) and c.weights(day, s).max() <= 0.10 + 1e-9


def test_curve_ignores_signal_day_and_next_day_returns_and_charges_fee():
    c, days = small_core(), sorted(small_core().caps)
    r = c.curve(days)
    assert r.index[0] == DAYS[302]
    free = c.curve(days, fee=0.0)
    assert (free - r).iloc[0] == pytest.approx(m.FEE)
    assert c.curve(days, lag=5).index[0] == DAYS[307]


def test_holm():
    np.testing.assert_allclose(dg.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_compare_accepts_tilt_strength():
    c, days = small_core(), sorted(small_core().caps)
    table = pd.DataFrame([(d, s, i / 60 - 0.5) for d in days for i, s in enumerate(NAMES)], columns=["date", "symbol", "p1"])
    flat = dg.compare(c, table, 1, "tim", pd.Series(0.0, c.wide.index), k=0.0)[0]
    assert flat["lech_sharpe"] == pytest.approx(0) and flat["lech_cagr"] == pytest.approx(0)
