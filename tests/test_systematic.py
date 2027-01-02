"""Vòng M: mô hình rủi ro, gộp tín hiệu, bộ tối ưu, mô phỏng, sổ thành tích, nối giá mới. Dữ liệu dựng tay, không đọc bảng thật."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from data import daily as feed
from systematic import attribution, base, combine, ledger, live, optimize, risk_model as rm, simulate

SECTORS = ["A", "B", "C"]


def world(days=700, names=150, seed=0):
    """Thế giới có nhân tố biết trước."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=days)
    columns = [f"S{i:03d}" for i in range(names)]
    beta = 1 + 0.4 * rng.standard_normal(names)
    market = 0.01 * rng.standard_normal(days)
    ret = np.outer(market, beta) + 0.015 * rng.standard_normal((days, names))
    close = pd.DataFrame(100 * np.cumprod(1 + ret, axis=0), index, columns)
    d = SimpleNamespace(index=index, columns=pd.Index(columns), close=close, ret=close.pct_change(fill_method=None), live=False)
    d.bench = pd.Series(1000 * np.cumprod(1 + market), index)
    d.volume = pd.DataFrame(1e6 * np.exp(rng.standard_normal((days, names)) * 0.3), index, columns)
    d.mcap = close * np.exp(rng.standard_normal(names)) * 1e8
    d.member = np.ones((days, names), bool)
    d.sector = pd.Series([SECTORS[i % 3] for i in range(names)], columns)
    d.weeks = base.week_ends(index)[52:]
    noise = lambda: pd.DataFrame(np.exp(rng.standard_normal((1, names)) * 0.3).repeat(len(d.weeks), 0) * 1e9, d.weeks, columns)
    return d, {k: noise() for k in base.FLOW + base.STOCK}


@pytest.fixture(scope="module")
def model():
    d, f = world()
    return d, f, rm.RiskModel(d, f, jobs=1)


def test_week_ends_bo_tuan_chua_het():
    days = pd.bdate_range("2024-01-01", "2024-01-17")  # thứ Tư
    assert list(base.week_ends(days, pd.Timestamp(0)).strftime("%d")) == ["05", "12"]


def test_standardize():
    rng = np.random.default_rng(0)
    x, cap = rng.standard_normal(200), rng.random(200) + 1
    x[5] = 100
    x[7] = np.nan
    z = rm.standardize(x, cap, np.ones(200, bool))
    known = np.arange(200) != 7
    assert abs((z * cap)[known].sum()) < 1e-9 and abs(z[known].std() - 1) < 1e-9
    assert z[7] == 0 and z[5] < 4


def test_hoi_quy_ra_dung_nhan_to_va_rang_buoc_nganh():
    rng = np.random.default_rng(1)
    n, sector = 120, np.arange(120) % 3
    x = np.column_stack([np.ones(n), *(sector == k for k in range(3)), rng.standard_normal(n)]).astype(float)
    cap = rng.random(n) + 0.5
    share = cap @ x[:, 1:4]
    fs = np.array([0.01, -0.02, 0.0])
    fs[2] = -(share[:2] @ fs[:2]) / share[2]
    truth = np.array([0.03, *fs, 0.005])
    got = rm.regress(x @ truth, x, cap, SECTORS)
    assert np.allclose(got, truth, atol=1e-10) and abs(share @ got[1:4]) < 1e-10


def test_nhan_to_thi_truong_theo_sat_moc(model):
    d, _, m = model
    both = pd.concat([m.f["market"], d.bench.pct_change()], axis=1).dropna()
    assert both.corr().iloc[0, 1] > 0.97


def test_du_bao_rui_ro_khong_nhin_tuong_lai(model):
    d, f, m = model
    w = m.first + 20
    cut = d.index[m.e.at[w]]
    e = SimpleNamespace(**d.__dict__)
    e.ret, e.close = d.ret.copy(), d.close.copy()
    e.ret.loc[e.ret.index > cut] *= 5
    again = rm.RiskModel(e, f, jobs=1)
    assert np.allclose(again.factor[w], m.factor[w]) and np.allclose(again.spec[w], m.spec[w], equal_nan=True)
    assert not np.allclose(again.factor[w + 5], m.factor[w + 5])


def test_du_bao_dung_co(model):
    """Danh mục chia đều: dao động thật phải gần dự báo."""
    d, _, m = model
    h = np.full(150, 1 / 150)
    real = (d.ret @ h).std() * 252 ** 0.5
    assert 0.8 < np.mean([m.volatility(h, w) for w in m.spec]) / real < 1.25


def test_hiep_phuong_sai_xac_dinh_duong(model):
    m = model[2]
    assert all(np.linalg.eigvalsh(f).min() > -1e-12 for f in m.factor.values())


def test_khu_nganh_beta_co(model):
    d, _, m = model
    raw = np.random.default_rng(0).standard_normal((4, 150))
    raw[3, 10:] = np.nan  # quá ít số liệu
    z = combine.neutralize(raw, m.e, 30)
    x = m.e.x[30]
    assert np.allclose(np.abs(z[:3]).sum(1), 1, atol=1e-5) and not z[3].any()
    for column in [1, 2, 3, m.names.index("beta"), m.names.index("size")]:
        assert np.abs(z[:3] @ x[:, column]).max() < 1e-5


def test_lai_tuan_sau_dung_khoang():
    index = pd.bdate_range("2024-01-01", periods=12)
    ret = pd.DataFrame({"A": np.arange(12) / 100.0}, index)
    fwd = combine.forward_returns(SimpleNamespace(ret=ret), np.array([1, 6]))
    want = np.prod([1 + k / 100 for k in range(3, 8)]) - 1  # khớp ở phiên 2, lãi phiên 3..7
    assert fwd[0, 0] == pytest.approx(want) and np.isnan(fwd[1, 0])


@pytest.mark.parametrize("method", combine.METHODS)
def test_ty_trong_tin_hieu_khong_nhin_tuong_lai(method):
    rng = np.random.default_rng(3)
    s = rng.standard_normal((260, 130)) * 0.01 + 0.0008
    families = np.array(["a", "b"] * 65)
    w = combine.weights(s, families, method, 150)
    changed = s.copy()
    changed[199:] = 9  # tuần 200 chỉ được biết các dòng tới 198
    again = combine.weights(changed, families, method, 150)
    assert np.allclose(w[:202], again[:202]) and np.isfinite(w).all()
    assert np.abs(w[150:]).sum(1) == pytest.approx(np.ones(110))


def test_so_tin_hieu_doc_lap():
    rng = np.random.default_rng(0)
    base_ = rng.standard_normal((2000, 5))
    copies = np.repeat(base_, 20, axis=1)
    assert combine.effective_number(copies)["effective"] == pytest.approx(5, rel=0.05)


def _inputs(m, seed=0):
    w = m.first + 10
    x, f, s = m.at(w)
    score = np.random.default_rng(seed).standard_normal(150)
    return score, np.ones(150, bool), x, f, s, m.names, 3


def test_mua_ban_khong_giu_moi_gioi_han(model):
    score, k, x, f, s, names, n = _inputs(model[2])
    h, status = optimize.long_short(score, np.zeros(150), k, x, f, s, names, n, 3e-4)
    L, b, tol = optimize.LS, h @ x, 1e-3
    assert status == "optimal" and np.abs(h).sum() > 0.2
    assert abs(h.sum()) < tol and np.abs(h).sum() <= L["gross"] + tol and np.abs(h).max() <= L["name"] + tol
    assert np.abs(b[1:4]).max() <= L["sector"] + tol and abs(b[names.index("beta")]) <= L["beta"] + tol
    assert np.abs(b[4:]).max() <= L["style"] + tol
    assert np.sqrt((b @ f @ b + (h ** 2 * s ** 2).sum()) * 252) <= L["vol"] + tol
    assert h @ score > 0


def test_chi_mua_quanh_danh_muc_goc(model):
    score, k, x, f, s, names, n = _inputs(model[2])
    b = np.zeros(150)
    b[:50] = 0.02
    h, status = optimize.long_only(score, b, b, k, x, f, s, names, n, 3e-4)
    assert status == "optimal" and h.sum() == pytest.approx(1) and h.min() >= 0
    assert np.abs(h - b).max() <= optimize.LO["name"] + 1e-3 and (h - b) @ score > 0


def test_phi_cao_thi_dung_yen(model):
    score, k, x, f, s, names, n = _inputs(model[2])
    b = np.zeros(150)
    b[:50] = 0.02
    h, _ = optimize.long_only(score, b, b, k, x, f, s, names, n, 1.0)
    assert np.abs(h - b).sum() < 1e-3


def test_mo_phong_tinh_tay():
    index = pd.bdate_range("2024-01-01", periods=8)
    ret = pd.DataFrame({"A": [0, 0, .5, .1, 0, .2, 0, 0], "B": [0, 0, .5, 0, .1, 0, 0, 0]}, index, dtype=float)
    d = SimpleNamespace(ret=ret, index=index)
    plan = {0: np.array([1.0, -0.5]), 1: None}
    path, book = simulate.run(d, np.array([1, 4]), [0, 1], lambda w, h: plan[w], cost=0.01)
    r = path["ret"]
    borrow = 0.5 * optimize.BORROW / 252
    assert index[2] not in r.index  # phiên khớp chưa được ăn lãi
    assert r[index[3]] == pytest.approx(0.1 - 1.5 * 0.01 - borrow)
    second = -0.5 / 1.1 * 0.1  # tỷ trọng đã trôi theo giá
    assert r[index[4]] == pytest.approx(second - 0.5 / 1.1 * optimize.BORROW / 252)
    assert path["turnover"].sum() == pytest.approx(1.5)


def test_phan_ra_cong_lai_bang_lai(model):
    d, _, m = model
    weeks = list(range(m.first, m.first + 6))
    rng = np.random.default_rng(0)
    book = {w: rng.dirichlet(np.ones(150)) for w in weeks}
    parts = attribution.daily(d, m, book, weeks)
    path, _ = simulate.run(d, m.e.at, weeks, lambda w, h: book[w], cost=0.0)
    assert np.allclose(parts.sum(axis=1), path["ret"], atol=1e-12)
    split, vol = attribution.risk_split(book[weeks[0]], *m.at(weeks[0]), m.e)
    assert split.sum() == pytest.approx(1) and vol == pytest.approx(m.volatility(book[weeks[0]], weeks[0]))


# ---------- sổ thành tích
def _rows(path, n=3):
    ledger.append(path, [{"kind": "day", "date": f"2027-01-0{i + 1}", "book": "core", "value": "0.01", "nav": "1.0"} for i in range(n)], now="t")


def test_so_phat_hien_sua_xoa_chen(tmp_path):
    p = tmp_path / "ledger.csv"
    _rows(p)
    _rows(p, 2)
    good = p.read_text(encoding="utf-8").splitlines()
    assert ledger.verify(ledger.read(p)) == 5
    for bad in (good[:2] + [good[2].replace("0.01", "0.09")] + good[3:], good[:2] + good[3:], good[:3] + [good[2]] + good[3:]):
        p.write_text("\n".join(bad) + "\n", encoding="utf-8")
        with pytest.raises(ledger.Broken):
            ledger.append(p, [])


def _table(day, **books):
    return pd.DataFrame([(pd.Timestamp(day), b, s, w) for b, h in books.items() for s, w in h.items()], columns=["decided", "book", "symbol", "weight"])


def test_so_gia_lap_chi_them_va_giu_so_cu(tmp_path):
    index = pd.bdate_range("2027-01-04", periods=6)
    ret = pd.DataFrame({"A": [0, .5, .01, .02, .03, .04], "B": [0, .5, 0, 0, 0, 0]}, index, dtype=float)
    table = _table("2027-01-04", core={"A": 1.0}, lo={"B": 1.0}, ls={"A": 1.0, "B": -1.0})
    live.record(tmp_path, table, ret.iloc[:4], 0.0)
    rows = ledger.read(tmp_path / "ledger.csv")
    core = [r for r in rows if r["book"] == "core"]
    assert [r["date"] for r in core] == ["2027-01-06", "2027-01-07"]  # quyết định 04, khớp cuối 05, lãi từ 06
    assert float(core[-1]["nav"]) == pytest.approx(1.01 * 1.02)
    live.record(tmp_path, table, ret.iloc[:4], 0.0)
    assert len(ledger.read(tmp_path / "ledger.csv")) == len(rows)  # chạy lại không ghi trùng
    ret.iloc[2, 0] = 0.05  # nguồn giá đổi số cũ
    _, _, warn = live.record(tmp_path, table, ret, 0.0)
    after = ledger.read(tmp_path / "ledger.csv")
    assert after[:len(rows)] == rows and len(warn) == 2 and ledger.verify(after)
    assert float([r for r in after if r["book"] == "core"][-1]["nav"]) == pytest.approx(1.01 * 1.02 * 1.03 * 1.04)


def test_sua_ty_trong_da_ghi_thi_bao(tmp_path):
    t = _table("2027-01-04", core={"A": 0.6, "B": 0.4})
    t.to_csv(tmp_path / "decisions.csv", index=False)
    ledger.append(tmp_path / "ledger.csv", [{"kind": "decision", "date": "2027-01-04", "book": "core", "value": ledger.weights_digest({"A": 0.6, "B": 0.4})}])
    assert live.check(tmp_path) == 1
    t.assign(weight=[0.7, 0.3]).to_csv(tmp_path / "decisions.csv", index=False)
    with pytest.raises(ledger.Broken):
        live.check(tmp_path)


def test_luc_nao_ra_quyet_dinh():
    t = _table("2026-12-23", core={"A": 1.0})
    day = pd.Timestamp
    assert live.due(day("2026-12-23"), t.iloc[:0])
    assert not live.due(day("2026-12-23"), t)
    assert live.due(day("2026-12-24"), t)       # thứ Sáu 25/12 nghỉ lễ nên thứ Năm là cuối tuần
    assert not live.due(day("2026-12-29"), t)
    assert live.due(day("2027-01-04"), t)       # lỡ hơn một tuần
    assert not live.new_quarter(day("2026-12-31"), t) and live.new_quarter(day("2027-01-08"), t)


# ---------- nối giá
def _prices(days, close, adj=None):
    close = np.asarray(close, float)
    return pd.DataFrame({"date": days, "symbol": "A", "open": close, "high": close, "low": close, "close": close,
                         "adj_close": close if adj is None else adj, "volume": 100.0})


NONE = pd.DataFrame({"date": pd.to_datetime([]), "symbol": [], "ratio": []})


def test_noi_gia_binh_thuong_va_co_tuc():
    d = pd.bdate_range("2027-01-04", periods=5)
    old, new = _prices(d[:4], [10, 11, 12, 13]), _prices(d[2:], [12, 13, 14], [11.4, 12.35, 14])  # cổ tức 5%
    out, why = feed.splice(old, new, NONE)
    assert why is None and list(out["close"]) == [10, 11, 12, 13, 14]
    assert out["adj_close"].pct_change().iloc[1] == pytest.approx(0.1) and out["adj_close"].iloc[3] == pytest.approx(12.35)


def test_noi_gia_co_tach_co_phieu():
    d = pd.bdate_range("2027-01-04", periods=5)
    old, new = _prices(d[:4], [100, 110, 120, 130]), _prices(d[2:], [60, 65, 66])
    split = pd.DataFrame({"date": [d[4]], "symbol": ["A"], "ratio": [2.0]})
    out, why = feed.splice(old, new, split)
    assert why is None and list(out["close"]) == [50, 55, 60, 65, 66] and out["volume"].iloc[0] == 200


def test_gia_lech_khong_giai_thich_duoc_thi_giu_ban_cu():
    d = pd.bdate_range("2027-01-04", periods=5)
    old = _prices(d[:4], [100, 110, 120, 130])
    out, why = feed.splice(old, _prices(d[2:], [40, 43, 44]), NONE)
    assert "lệch" in why and out.equals(old)
    assert feed.splice(old, _prices(d[4:], [131]), NONE)[1] == "không có ngày trùng"


def test_phien_hom_nay_chua_dong_thi_khong_lay():
    assert feed.last_closed(pd.Timestamp("2027-01-05 15:00")) == pd.Timestamp("2027-01-04")
    assert feed.last_closed(pd.Timestamp("2027-01-05 21:45")) == pd.Timestamp("2027-01-05")
