"""Phần dễ sai của lab/lich_su.py: đọc nhầm khối, đơn vị, mã thiếu, cắt ngày, phí, cửa sổ nắm giữ."""
import numpy as np
import pandas as pd
import pytest

from lab import lich_su as L

TEXT = """Tiêu đề file

  Average Value Weighted Returns -- Monthly
 ,SMALL LoBM,BIG HiBM
202410 ,1.00 ,-99.99
202411 ,2.00 ,3.00
202412 ,9.00 ,9.00

  Average Equal Weighted Returns -- Monthly
,SMALL LoBM,BIG HiBM
202410 ,50.0 ,50.0

  Average Value Weighted Returns -- Annual
,SMALL LoBM,BIG HiBM
2024 ,70.0 ,70.0
"""


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(L, "blocks", lambda f: L.parse(TEXT))


def test_reads_value_weighted_monthly_block_and_cuts_holdout(fake):
    t = L.monthly("x", "value", "weight", "returns")
    assert str(t.index[-1]) == "2024-11" and len(t) == 2
    assert np.isnan(t["BIG HiBM"].iloc[0]) and t["BIG HiBM"].iloc[1] == 3.0


def table(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame(cols, index=pd.period_range("2000-01", periods=n, freq="M"))


def test_fee_by_hand():
    t = table(momentum=[0.0] * 12)
    r = L.simulate(t, {"momentum": 1.0}, 10)
    month = 3 * 2 * 0.001 / 12
    assert r.iloc[0] == pytest.approx((1 - 0.001) * (1 - month) - 1) and r.iloc[5] == pytest.approx(-month)
    assert (L.simulate(t, {"momentum": 1.0}, 10, mult=0) == 0).all()


def test_rebalance_between_sleeves_by_hand():
    t = table(market=[0.10, 0.0], value=[0.0, 0.0])
    r = L.simulate(t, {"market": 0.5, "value": 0.5}, 100, mult=1)
    after = np.array([0.5 * 1.1, 0.5 * (1 - 0.02 / 12)])
    traded = np.abs(0.5 - after / after.sum()).sum()
    assert r.iloc[1] == pytest.approx((1 - traded * 0.01) * (1 - 0.5 * 0.02 / 12) - 1)


def test_future_returns_do_not_change_past():
    rng = np.random.default_rng(0)
    t = table(**{n: rng.normal(0.01, 0.05, 60) for n in L.FOUR})
    late = t.copy()
    late.iloc[40:] = 0.5
    w = L.VARIANTS["ca_bon"]
    assert np.allclose(L.simulate(t, w, 10)[:40], L.simulate(late, w, 10)[:40])


def test_lose_rates_and_stats():
    m = table(x=[0.01] * 240)["x"]
    out = L.lose_rates(m + 0.001, m)
    assert (out[["p_thua_truot", "p_thua_roi", "p_thua_bootstrap"]] == 0).all().all()
    assert out.set_index("years").n_roi.to_dict() == {1: 20, 3: 6, 5: 4, 10: 2}
    s = L.stats(table(x=[-0.5, 0.0, 1.0])["x"], table(x=[0.0] * 3)["x"])
    assert s["max_drawdown"] == pytest.approx(0.5) and s["cagr"] == pytest.approx(0)


def test_missing_month_raises():
    with pytest.raises(ValueError):
        L.simulate(table(value=[0.0, np.nan]), {"value": 1.0}, 10)


def test_registered_variants():
    assert len(L.VARIANTS) == 8 and all(sum(w.values()) == pytest.approx(1) for w in L.VARIANTS.values())


def test_holm():
    assert L.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def fake_factors(n=80, k=12):
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(0.003, 0.03, (n, k)), index=pd.period_range("1970-01", periods=n, freq="M"),
                        columns=[f"f{i:02d}" for i in range(k)])


def test_ml_features_ignore_future_and_target_is_next_month():
    from lab import lich_su_ml as M
    r = fake_factors()
    late = r.copy()
    late.iloc[60:] *= -3
    a, b = M.panel(r).set_index(["t", "factor"]), M.panel(late).set_index(["t", "factor"])
    past = a.index.get_level_values("t") < r.index[60]
    pd.testing.assert_frame_equal(a.loc[past, M.FEATURES + ["vol"]], b.loc[a.index[past], M.FEATURES + ["vol"]])
    assert a.loc[(r.index[50], "f03"), "next"] == r.iloc[51, 3]


def test_ml_training_stops_before_prediction_and_uses_published_only(monkeypatch):
    from lab import lich_su_ml as M
    p = M.panel(fake_factors(k=14))
    year = pd.Series({f"f{i:02d}": 1960.0 if i < 11 else 1976.0 for i in range(14)})
    seen = []

    class Spy:
        def fit(self, x, y):
            seen.append(p.loc[x.index])
            return self

        def predict(self, x):
            return np.zeros(len(x))
    monkeypatch.setattr(M, "model", lambda *a: Spy())
    out = M.predict(p, year, "ridge", 1.0, ("1976-01", "1976-06"), True)
    assert (seen[0]["t"] + 1).max() == pd.Period("1975-12", "M") and str(out["t"].min()) == "1975-12"
    assert out["factor"].nunique() == 11 and seen[0]["factor"].nunique() == 11


def test_ml_book_by_hand():
    from lab import lich_su_ml as M
    t = pd.Period("2000-01", "M")
    s = pd.DataFrame({"t": t, "factor": list("abc"), "vol": [.1, .1, .1], "next": [.01, .02, .03], "score": [1, 2, 3]})
    assert M.book(s).to_dict() == pytest.approx({t + 1: .03 - 2 * .001})
    assert M.book(s, "spread").iloc[0] == pytest.approx(.03 - .01 - 4 * .001)
