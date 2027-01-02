import numpy as np
import pandas as pd
import pytest

from lab import bien_dong as B
from lab import bien_dong_l3a as L
from lab import bien_dong_l3b as K
from lab import bien_dong_l3c as C
from portfolio import har


def fake(n=1800, seed=0):
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(np.convolve(rng.normal(0, 0.15, n + 50), np.ones(50) / 7, "valid")[:n])
    r = pd.Series(vol * rng.standard_t(6, n), pd.bdate_range("2000-01-03", periods=n))
    return pd.DataFrame({"r": r, "g": r ** 2 * rng.uniform(0.5, 1.5, n)})


def level(x):
    return pd.Series(20 + np.arange(len(x)) % 7, x.index, dtype=float)


def test_har_khop_ban_web():
    x = fake()
    close = (1 + x["r"]).cumprod()
    f = L.features(x.iloc[1:], level(x), x)  # har.forecast mất dòng đầu vì pct_change
    days = x.index[[900, 1300, 1799]]
    mine = np.sqrt(L.regress(f, ["d", "w", "m"], False).clip(lower=1e-6) * 252).reindex(days)
    np.testing.assert_allclose(mine, har.forecast(close, days), rtol=1e-6)


@pytest.mark.parametrize("name", list(L.LINEAR))
def test_tuong_lai_khong_doi_du_bao(name):
    """Bóp méo mọi giá trị sau ngày i thì dự báo và khoảng kẹp tại i không được đổi."""
    x, i = fake(), 1500
    y = x.copy()
    y.iloc[i + 1:] *= 7
    vx, vy = level(x), level(x)
    vy.iloc[i:] = 90  # VIX của chính ngày i cũng chưa được dùng
    out = []
    for z, v in ((x, vx), (y, vy)):
        f = L.features(z, v, z)
        out.append(L.clip(L.regress(f, L.LINEAR[name][2], L.LINEAR[name][1]), f["target"]).iloc[i])
    assert np.isfinite(out[0]) and out[0] == pytest.approx(out[1], rel=1e-9)


def test_muc_tieu_bat_dau_tu_phien_sau():
    x = fake()
    f = L.features(x, level(x), x)
    assert f["target"].iloc[1000] == pytest.approx((x["r"].iloc[1001:1023] ** 2).mean())
    assert L.ends(x.index).iloc[1000] == x.index[1022]


def test_gjr_khop_goi_arch():
    from arch import arch_model
    r = fake()["r"]
    p = B.gjr_params(r)
    fixed = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, o=1, q=1, rescale=False).fix(p)
    theirs = fixed.forecast(horizon=22, reindex=False).variance.to_numpy()[-1].mean() / 1e4
    assert B.gjr_mean(B.gjr_filter(r, p)[-1], p, 22) - (p[0] / 100) ** 2 == pytest.approx(theirs, rel=1e-3)


def test_loghar_truc_tiep_khong_nhin_truoc():
    r = fake()["r"].to_numpy()
    now, fit, at = B.loghar(r, 63)
    assert at.max() == len(r) - 1 - 63 and 0 < now < 0.01
    assert B.loghar(r[:1500], 63)[0] != now


def test_doi_trung_binh_dung_gia_dinh():
    r = fake()["r"]
    for name, method in B.METHODS.items():
        for h, s in method(r, (21, 252), np.random.default_rng(0)).items():
            assert B.shift(s, 0.08, h).mean() == pytest.approx(1.08 ** (h / 252) - 1), name


def test_kiem_dinh_dung_co():
    """Phân phối đúng thì hiếm khi bị bác; phân phối quá hẹp thì phải bị bác."""
    rng = np.random.default_rng(1)
    good = [K.tests(rng.uniform(size=300)) for _ in range(200)]
    for c in ("kupiec_50", "kupiec_80", "christ_80", "pit_ks", "pit_berkowitz"):
        assert np.mean([t[c] < 0.05 for t in good]) < 0.12, c
    from scipy.stats import norm
    narrow = K.tests(norm.cdf(rng.normal(0, 1.5, 300)))
    assert narrow["kupiec_80"] < 0.01 and narrow["pit_berkowitz"] < 0.01


def test_ty_trong_tre_hai_phien_va_phi():
    days = pd.bdate_range("2020-01-01", "2020-04-30")
    r, rf = pd.Series(0.01, days), pd.Series(0.0, days)
    f = pd.Series(np.where(days < "2020-02-15", 0.15, 0.30), days)
    x, w = C.run_rule(f, r, rf, 0.15)
    end = days[days.to_period("M") == "2020-02"][-1]
    i = days.get_loc(end)
    assert w[days[i + 1]] == 1.0 and w[days[i + 2]] == 0.5
    assert x[days[i + 2]] == pytest.approx(0.005 - 0.5 * 0.0010)
    assert x[days[i + 3]] == pytest.approx(0.005)


def test_outlook_chi_dung_du_lieu_toi_ngay():
    r = fake()["r"]
    day = r.index[1500]
    changed = r.copy()
    changed.iloc[1501:] = -0.05
    a, b = B.outlook(r, day), B.outlook(changed, day)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.index) == ["1 tháng", "3 tháng", "12 tháng"]
    for _, x in a.iterrows():
        assert x["q05"] < x["q25"] < x["q50"] < x["q75"] < x["q95"] and x["lo0"] >= x["lo10"] >= x["lo20"] >= x["lo30"]
    assert B.outlook(r, day, mean=0.0).loc["12 tháng", "lo10"] > a.loc["12 tháng", "lo10"]
    with pytest.raises(ValueError):
        B.outlook(r.iloc[:200])
