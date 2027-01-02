"""M2. Hơn 200 tín hiệu, dấu chốt trước theo tài liệu: điểm cao = kỳ vọng lãi hơn.

Mỗi họ là một hàm trả {tên: bảng [ngày hoặc tuần, mã]}. Mọi phép cuộn chỉ nhìn về quá khứ.
Công thức `wq_*` lấy từ phụ lục "101 Formulaic Alphas"; vwap không có nên thay bằng (cao + thấp + đóng) / 3,
rồi lấy trung bình 5 và 21 phiên vì bản gốc giữ trung bình 2 phiên, quá nhanh cho lịch tuần.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import base

WARM = 900  # phiên cần trước tuần đầu tiên


def _mean(x, n):
    return x.rolling(n, max(2, int(n * 0.7))).mean()


def _std(x, n):
    return x.rolling(n, max(3, int(n * 0.7))).std()


def _corr(x, y, n):
    ok = x.notna() & y.notna()
    x, y = x.where(ok), y.where(ok)
    mx, my = _mean(x, n), _mean(y, n)
    c = _mean(x * y, n) - mx * my
    v = (_mean(x * x, n) - mx ** 2) * (_mean(y * y, n) - my ** 2)
    return (c / np.sqrt(v.where(v > 1e-18))).clip(-1, 1)


def _rank(x):
    return x.rank(axis=1, pct=True)


def _ts_rank(x, n):
    return x.rolling(n, max(3, int(n * 0.7))).rank(pct=True)


def _linear(x, n):
    """Trung bình có trọng số giảm dần đều, phiên mới nặng nhất."""
    return sum(x.shift(k) * (n - k) for k in range(n)) * 2 / (n * (n + 1))


def _per(x, by):
    return x.div(by.where(by.abs() > 1e-12))


class Weekly(dict):
    """Chỉ giữ các dòng cuối tuần, để hàng trăm bảng ngày không chiếm hết RAM."""

    def __init__(self, weeks):
        super().__init__()
        self.weeks = weeks

    def __setitem__(self, key, table):
        super().__setitem__(key, table.reindex(self.weeks).astype(np.float32))

    def __ior__(self, other):
        for k, v in other.items():
            self[k] = v
        return self


def momentum(q):
    r, e = q.logret, q.specific
    out = Weekly(q.weeks)
    out |= {f"mom_{n}_{s}": r.shift(s).rolling(n - s, int((n - s) * 0.7)).sum()
           for n, s in ((63, 21), (126, 21), (189, 21), (252, 21), (378, 21), (504, 252), (63, 5), (126, 5))}
    out |= {f"rev_{n}": -r.rolling(n, n - 1).sum() for n in (5, 10, 21, 42)}
    out |= {f"rev_long_{n}": -r.shift(252).rolling(n - 252, int((n - 252) * 0.7)).sum() for n in (756, 1008)}
    for n in (63, 126, 252):
        out[f"mom_vol_{n}"] = _per(r.shift(21).rolling(n - 21, int(n * 0.6)).sum(), _std(r, n))
        out[f"resmom_{n}"] = _per(e.shift(21).rolling(n - 21, int(n * 0.6)).sum(), _std(e, n))
        out[f"mom_accel_{n}"] = r.rolling(n // 2, n // 3).sum() - r.shift(n // 2).rolling(n // 2, n // 3).sum()
    for n in (5, 10, 21):
        out[f"resrev_{n}"] = -_per(e.rolling(n, n - 1).sum(), _std(e, 126))
    return out


def risk(q):
    r, e, b = q.logret, q.specific, q.market_frame
    out = Weekly(q.weeks)
    for n in (21, 63, 126, 252):
        out[f"vol_{n}"] = -_std(r, n)
        out[f"idio_{n}"] = -_std(e, n)
        out[f"range_{n}"] = -_mean(np.log(q.high / q.low), n)
    for n in (63, 252):
        out[f"downside_{n}"] = -np.sqrt(_mean(r.clip(upper=0) ** 2, n))
        out[f"skew_{n}"] = -r.rolling(n, int(n * 0.7)).skew()
        out[f"idio_skew_{n}"] = -e.rolling(n, int(n * 0.7)).skew()
        out[f"kurt_{n}"] = -r.rolling(n, int(n * 0.7)).kurt()
        out[f"corr_market_{n}"] = -_corr(r, b, n)
        out[f"tail_beta_{n}"] = -_per(_mean(r * b.clip(upper=0), n), _mean(b.clip(upper=0) ** 2, n))
    out["max_21"] = -r.rolling(21, 15).max()
    out["max_63"] = -r.rolling(63, 44).max()
    out["min_21"] = r.rolling(21, 15).min()
    out["vol_change_21"] = -_per(_std(r, 21), _std(r, 252))
    out["vol_change_63"] = -_per(_std(r, 63), _std(r, 252))
    out["vol_of_vol"] = -_per(_std(_std(r, 21), 252), _mean(_std(r, 21), 252))
    return out


def liquidity(q):
    money, r = q.money, q.logret
    turn = _per(money, q.cap)
    out = Weekly(q.weeks)
    for n in (21, 63, 252):
        out[f"illiq_{n}"] = np.log(_mean(_per(r.abs(), money), n).where(lambda v: v > 0))
        out[f"turnover_{n}"] = -_mean(turn, n)
    for a, b in ((5, 63), (21, 252), (63, 252)):
        out[f"volume_shock_{a}"] = _per(_mean(money, a), _mean(money, b))
    for n in (63, 252):
        out[f"turnover_cv_{n}"] = -_per(_std(turn, n), _mean(turn, n))
    out["turnover_trend"] = -_per(_mean(turn, 63), _mean(turn.shift(63), 252))
    return out


def path(q):
    c, r = q.adj, q.logret
    out = Weekly(q.weeks)
    out |= {f"high_{n}": c / c.rolling(n, int(n * 0.7)).max() for n in (63, 126, 252)}
    out |= {f"low_{n}": c / c.rolling(n, int(n * 0.7)).min() for n in (126, 252)}
    out |= {f"ma_{n}": c / _mean(c, n) for n in (50, 100, 200)}
    out |= {f"below_ma_{n}": -c / _mean(c, n) for n in (10, 20)}
    out |= {f"cross_{a}_{b}": _mean(c, a) / _mean(c, b) for a, b in ((20, 100), (50, 200))}
    log = np.log(c)
    for n in (63, 126, 252):
        t = pd.DataFrame(np.broadcast_to(np.arange(len(c))[:, None], c.shape), c.index, c.columns).astype(float)
        out[f"trend_quality_{n}"] = _corr(log, t.where(log.notna()), n)
        total = r.rolling(n, int(n * 0.7)).sum()
        out[f"smooth_{n}"] = np.sign(total) * (_mean((r > 0).astype(float), n) - _mean((r < 0).astype(float), n))
        out[f"drawdown_{n}"] = (c / c.rolling(n, int(n * 0.7)).max()).rolling(n, int(n * 0.7)).min()
    return out


def intraday(q):
    night = np.log(q.open / q.close.shift(1)).clip(-0.5, 0.5)
    day = np.log(q.close / q.open).clip(-0.5, 0.5)
    place = _per((q.close - q.low) - (q.high - q.close), q.high - q.low)
    out = Weekly(q.weeks)
    for n in (21, 63, 252):
        out[f"overnight_{n}"] = _mean(night, n)
        out[f"daytime_{n}"] = -_mean(day, n)
        out[f"tug_{n}"] = _mean(night, n) - _mean(day, n)
    for n in (5, 21, 63):
        out[f"close_place_{n}"] = -_mean(place, n)
    out["gap_vol_63"] = -_std(night, 63)
    out["gap_share_63"] = -_per(_std(night, 63), _std(day, 63))
    return out


def volume_price(q):
    r, money = q.logret, q.money
    change = np.log(money.where(money > 0)).diff()
    out = Weekly(q.weeks)
    for n in (21, 63, 252):
        out[f"corr_ret_volume_{n}"] = -_corr(r, change, n)
        out[f"corr_abs_volume_{n}"] = -_corr(r.abs(), change, n)
        out[f"signed_volume_{n}"] = _per(_mean(np.sign(r) * money, n), _mean(money, n))
        up = money.where(r > 0, 0.0)
        out[f"up_volume_{n}"] = _per(_mean(up, n), _mean(money, n)) - _mean((r > 0).astype(float), n)
    for n in (21, 63):
        out[f"heavy_return_{n}"] = -_per(_mean(r * money, n), _mean(money, n))
        out[f"autocorr_{n}"] = -_corr(r, r.shift(1), n)
    out["delay"] = _corr(r, q.market_frame.shift(1), 252)
    return out


def seasonal(q):
    """Lãi của cùng quãng 21 phiên tới, ở các năm trước (Heston và Sadka)."""
    r = q.logret
    month = r.rolling(21, 15).sum()
    same = {k: month.shift(252 * k - 21) for k in (1, 2, 3)}
    year = {k: r.shift(252 * (k - 1)).rolling(252, 180).sum() / 12 for k in (1, 2, 3)}
    out = Weekly(q.weeks)
    out |= {f"season_{k}": same[k] for k in same}
    out["season_mean"] = sum(same.values()) / 3
    out["season_net"] = sum(same[k] - year[k] for k in same) / 3
    return out


def worldquant(q):
    o, h, l, c, v, r = q.open, q.high, q.low, q.close, q.volume, q.ret
    w = (h + l + c) / 3
    adv = _mean(c * v, 20)
    busy = _per(c * v, adv)
    # Mức giá và số cổ phiếu so GIỮA các mã phải là mức thật lúc đó (nhân lại hệ số tách), còn chênh lệch theo thời gian
    # thì chia cho giá. Dùng thẳng giá đã điều chỉnh sẽ lộ các lần tách cổ phiếu về sau.
    raw, shares = q.factor, v / q.factor
    rk, d = _rank, lambda x, n: x - x.shift(n)
    ro, rh, rl, rc, rv, rw = (rk(x) for x in (o * raw, h * raw, l * raw, c * raw, shares, w * raw))
    corr, tr = _corr, _ts_rank
    body = _per(c - o, o)
    logv = np.log(v.where(v > 0))
    a = {
        2: -corr(rk(d(logv, 2)), rk(body), 6), 3: -corr(ro, rv, 10), 4: -tr(rl, 9),
        5: rk(o / _mean(w, 10)) * -rk(c / w).abs(), 6: -corr(o, v, 10),
        8: -rk(d(o.rolling(5).sum() * r.rolling(5).sum(), 10) / c),
        11: (rk((w / c - 1).rolling(3).max()) + rk((w / c - 1).rolling(3).min())) * rk(_per(d(v, 3), _mean(v, 20))),
        12: -np.sign(d(v, 1)) * r, 13: -rk(corr(rc, rv, 5) * _std(rc, 5) * _std(rv, 5)),
        14: -rk(d(r, 3)) * corr(o, v, 10), 15: -rk(corr(rh, rv, 3)).rolling(3).sum(),
        16: -rk(corr(rh, rv, 5) * _std(rh, 5) * _std(rv, 5)),
        17: -rk(tr(c, 10)) * rk(d(d(c, 1), 1) / c) * rk(tr(busy, 5)),
        18: -rk(_std(body.abs(), 5) + body + corr(c, o, 10)),
        20: -rk(o / h.shift(1)) * rk(o / c.shift(1)) * rk(o / l.shift(1)),
        22: -d(corr(h, v, 5), 5) * rk(_std(c, 20) / c), 25: rk(-r * adv * (h - c) / c),
        26: -corr(tr(v, 5), tr(h, 5), 5).rolling(3).max(),
        30: (1 - rk(np.sign(r) + np.sign(r.shift(1)) + np.sign(r.shift(2)))) * _per(_mean(v, 5), _mean(v, 20)),
        33: rk(o / c - 1), 34: rk((1 - rk(_per(_std(r, 3), _std(r, 5)))) + (1 - rk(d(c, 1) / c))),
        35: tr(v, 32) * (1 - tr(c + h - l, 16)) * (1 - tr(r, 32)),
        37: rk(corr((o - c).shift(1), c, 200)) + rk(o / c), 38: -rk(tr(c, 10)) * rk(c / o),
        40: -rk(_std(h, 10) / c) * corr(h, v, 10), 41: np.sqrt(h * l) / w - 1, 42: _per(rk(w / c), rk((w + c) * raw)),
        43: tr(busy, 20) * tr(-d(c, 7), 8), 44: -corr(h, rv, 5),
        45: -rk(_mean(c.shift(5), 20) * raw) * corr(c, v, 3) * rk(corr(_mean(c, 5), _mean(c, 20), 3)),
        50: -rk(corr(rv, rw, 5)).rolling(5).max(),
        52: (l.rolling(5).min().shift(5) / l.rolling(5).min() - 1)
            * rk(r.rolling(240, 180).sum() - r.rolling(20).sum()) * tr(v, 5),
        53: -d(_per((c - l) - (h - c), (c - l).where(c > l)).clip(-50, 1), 9),
        55: -corr(rk(_per(c - l.rolling(12).min(), h.rolling(12).max() - l.rolling(12).min())), rv, 6),
        60: -(2 * rk(_per((c - l) - (h - c), h - l) * busy)), 83: _per(rk(((h - l) / _mean(c, 5)).shift(2)) * rv
                                                                   * (w - c), h - l),
        101: _per(c - o, h - l)}
    a[57] = -(c / w - 1)
    out = Weekly(q.weeks)
    for k, x in a.items():
        x = x.replace([np.inf, -np.inf], np.nan)
        for n in (5, 21):
            out[f"wq{k}_{n}"] = _mean(x, n)
    return out


def _fundamental(q):
    """Họ `value`, `quality`, `growth`, `issuance`: bảng TUẦN."""
    f, cap = q.fund, q.week_cap
    rev, gp, op, ni, cfo, capex = (f[k] for k in base.FLOW)
    eq, at, sh = f["equity"], f["total_assets"], f["shares"]
    eqp, atp, revp = eq.where(eq > 0), at.where(at > 0), rev.where(rev > 0)
    fcf = cfo - capex
    value = {"ep": ni / cap, "bp": eq / cap, "sp": rev / cap, "cfp": cfo / cap, "fcfp": fcf / cap, "opp": op / cap,
             "gpp": gp / cap, "ap": at / cap}
    out_v = dict(value)
    for k in ("ep", "sp", "cfp", "bp", "opp"):
        h = value[k]
        out_v[f"{k}_own"] = (h - h.rolling(156, 78).mean()) / h.rolling(156, 78).std()
    level = {"roe": ni / eqp, "roa": ni / atp, "gpa": gp / atp, "opa": op / atp, "cfoa": cfo / atp, "fcfa": fcf / atp,
             "gross_margin": gp / revp, "op_margin": op / revp, "net_margin": ni / revp, "fcf_margin": fcf / revp,
             "asset_turn": rev / atp, "cash_quality": (cfo - ni) / atp, "low_leverage": -np.log(atp / eqp),
             "low_capex": -capex / atp, "roic": op / (eqp + (atp - eqp) * 0.5)}
    quality = dict(level)
    quality |= {f"{k}_stable": -level[k].rolling(156, 78).std() for k in ("roa", "gross_margin", "op_margin")}
    growth = {}
    for k in ("roe", "roa", "gpa", "gross_margin", "op_margin", "net_margin", "fcf_margin", "asset_turn", "cfoa",
              "low_leverage"):
        growth[f"{k}_up"] = level[k] - level[k].shift(52)
    for n in (26, 52):
        growth[f"rev_growth_{n}"] = rev / revp.shift(n) - 1
        growth[f"ni_growth_{n}"] = (ni - ni.shift(n)) / atp.shift(n)
        growth[f"gp_growth_{n}"] = (gp - gp.shift(n)) / atp.shift(n)
        growth[f"cfo_growth_{n}"] = (cfo - cfo.shift(n)) / atp.shift(n)
    yearly = rev / revp.shift(52) - 1
    growth["rev_accel"] = yearly - yearly.shift(26)
    issuance = {}
    for n in (26, 52, 104):
        issuance[f"low_issue_{n}"] = -np.log(sh / sh.shift(n))
        issuance[f"low_asset_growth_{n}"] = -(at / atp.shift(n) - 1)
    issuance["low_equity_growth"] = -(eq / eqp.shift(52) - 1)
    issuance["low_capex_growth"] = -(capex - capex.shift(52)) / atp.shift(52)
    issuance["low_noa_growth"] = -((at - at.shift(52)) - (rev - rev.shift(52)) * 0.5) / atp.shift(52)
    return {"value": out_v, "quality": quality, "growth": growth, "issuance": issuance}


def event(q):
    """Bất ngờ kết quả kinh doanh và giao dịch nội bộ: số cuối tháng gần nhất, tối đa 40 ngày tuổi."""
    x = q.events
    fresh = np.exp(-x["days_since_ann"] / 45)
    out = {"sue_eps": x["sue_eps"], "sue_rev": x["sue_rev"], "ann_ret": x["ann_ret"],
           "sue_eps_fresh": x["sue_eps"] * fresh, "sue_rev_fresh": x["sue_rev"] * fresh,
           "ann_ret_fresh": x["ann_ret"] * fresh,
           "sue_both": _rank(x["sue_eps"]) + _rank(x["sue_rev"]), "sue_react": _rank(x["sue_eps"]) + _rank(x["ann_ret"])}
    for n in (90, 180):
        out[f"ins_buyers_{n}"] = x[f"ins_buyers_{n}"]
        out[f"ins_net_{n}"] = x[f"ins_net_mcap_{n}"]
        out[f"ins_officer_{n}"] = x[f"ins_officer_buy_{n}"]
        out[f"ins_few_sellers_{n}"] = -x[f"ins_sellers_{n}"]
    return out


FAMILIES = {"momentum": momentum, "risk": risk, "liquidity": liquidity, "path": path, "intraday": intraday,
            "volume_price": volume_price, "seasonal": seasonal, "worldquant": worldquant, "event": event}
FUNDAMENTAL = ("value", "quality", "growth", "issuance")


class Inputs:
    pass


def inputs(d, fund, specific, weeks):
    """Cắt bớt lịch sử không cần để nhẹ máy."""
    q = Inputs()
    first = max(0, d.index.get_loc(weeks[0]) - WARM - 300)
    cut = lambda x: x.iloc[first:].astype(np.float32)
    for k in ("open", "high", "low", "close", "volume", "factor"):
        setattr(q, k, cut(getattr(d, k)))
    q.adj = cut(d.adj_close)
    q.ret = cut(d.ret)
    q.logret = cut(np.log1p(d.ret.clip(lower=-0.95)))
    q.specific = cut(specific)
    q.money = (q.close * q.volume).astype(np.float32)
    q.cap = cut(d.mcap)
    q.market = np.log(d.bench).diff().iloc[first:]
    q.market_frame = pd.DataFrame(np.repeat(q.market.to_numpy()[:, None], q.close.shape[1], 1), q.close.index,
                                  q.close.columns).where(q.ret.notna())
    q.weeks = weeks
    return q


def _events(d, weeks):
    x = base.m.table("features_new")
    x = x[x["date"] <= weeks[-1]]
    out = {}
    for c in x.columns.drop(["date", "symbol"]):
        w = x.pivot(index="date", columns="symbol", values=c).reindex(columns=d.columns).astype(float)
        k = w.index.searchsorted(weeks, side="right") - 1
        v = w.to_numpy()[np.maximum(k, 0)]
        age = np.array([(day - w.index[max(i, 0)]).days if i >= 0 else 999 for day, i in zip(weeks, k)])
        if c == "days_since_ann":
            v = v + age[:, None]
        v[age > 40] = np.nan
        out[c] = pd.DataFrame(v, weeks, d.columns)
    return out


def _run(name, q, weeks, columns):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if name == "fundamental":
            found = {(fam, k): v for fam, g in _fundamental(q).items() for k, v in g.items()}
        else:
            found = {(name, k): v for k, v in FAMILIES[name](q).items()}
    keys = list(found)
    out = np.empty((len(keys), len(weeks), len(columns)), np.float32)
    for i, k in enumerate(keys):
        out[i] = found[k].replace([np.inf, -np.inf], np.nan).reindex(index=weeks, columns=columns).to_numpy()
    return keys, out


def build(d, fund, specific, weeks=None, jobs=5):
    """(danh sách (họ, tên), mảng [tín hiệu, tuần, mã]) giá trị thô."""
    weeks = d.weeks if weeks is None else weeks
    q = inputs(d, fund, specific, weeks)
    small = Inputs()
    small.fund, small.week_cap = fund, d.mcap.astype(float).reindex(d.weeks)
    ev = Inputs()
    ev.events = _events(d, weeks)
    source = {"fundamental": small, "event": ev}
    jobs_ = [delayed(_run)(n, source.get(n, q), weeks, d.columns) for n in ["worldquant", "fundamental", "risk", "path",
             "volume_price", "momentum", "intraday", "liquidity", "seasonal", "event"]]
    parts = Parallel(jobs)(jobs_)
    return [k for p in parts for k in p[0]], np.concatenate([p[1] for p in parts])
