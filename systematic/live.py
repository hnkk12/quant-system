"""M4. `run.py daily`: giá mới -> rủi ro -> quyết định tuần -> định giá sổ giả lập -> trang hang_ngay.html.

Ba sổ giả lập, đi tới từ ngày bắt đầu, không bao giờ lùi: `core` (50 công ty lớn, cân mỗi quý), `ls` (mua/bán khống
trung hòa, cân mỗi tuần), `lo` (chỉ mua, lệch khỏi core có kiểm soát). Không nối với sàn nào.
Quyết định ngày D khớp ở giá đóng cửa phiên sau D. Bỏ lỡ ngày chạy thì không quyết định bù.
"""
import json

import numpy as np
import pandas as pd

from data import daily as feed
from data.config import ROOT
from monitor.alerts import NYSE, missed_periods

from . import attribution, base, combine, ledger, optimize, risk_model, simulate

TRACK = ROOT / "track"
SINCE = pd.Timestamp("2017-01-01")
METHOD, WEEKS = "C5", 130
CAPITAL = 10000
BOOKS = {"core": "50 công ty lớn", "lo": "Chỉ mua, nghiêng theo tín hiệu", "ls": "Mua/bán khống trung hòa"}
DRIFT = 0.0010           # định giá lại lệch hơn mức này so với số đã ghi thì báo


def decisions(folder=TRACK):
    path = folder / "decisions.csv"
    if not path.exists():
        return pd.DataFrame(columns=["decided", "book", "symbol", "weight"])
    return pd.read_csv(path, parse_dates=["decided"], keep_default_na=False)


def check(folder=TRACK):
    """Kiểm chuỗi băm và tỷ trọng đã ghi. Trả số dòng."""
    rows = ledger.read(folder / "ledger.csv")
    ledger.verify(rows)
    table = {(f"{k[0]:%Y-%m-%d}", k[1]): dict(zip(g["symbol"], g["weight"].astype(float)))
             for k, g in decisions(folder).groupby(["decided", "book"])}
    sealed = {(r["date"], r["book"]): r["value"] for r in rows if r["kind"] == "decision"}
    if set(sealed) != set(table):
        raise ledger.Broken("decisions.csv và ledger.csv không cùng danh sách quyết định")
    for key, digest in sealed.items():
        if ledger.weights_digest(table[key]) != digest:
            raise ledger.Broken(f"tỷ trọng ngày {key[0]}, sổ {key[1]} đã bị sửa")
    return len(rows)


def week_done(day):
    """`day` có phải phiên cuối của tuần không (tính cả tuần có thứ Sáu nghỉ lễ)."""
    left = pd.bdate_range(day + pd.Timedelta(days=1), day.to_period("W-FRI").end_time.normalize())
    return len(left.difference(NYSE().holidays(day, day + pd.Timedelta(days=7)))) == 0


def due(last, table):
    """Lần đầu; phiên cuối tuần; hoặc đã lỡ hơn một tuần."""
    if table.empty:
        return True
    before = table["decided"].max()
    return last > before and (week_done(last) or (last - before).days >= 7)


def new_quarter(last, table):
    done = table.loc[table["book"] == "core", "decided"]
    return done.empty or (last.year, last.quarter) != (done.max().year, done.max().quarter)


def signal_weights(s, keys, last, folder=TRACK):
    """Tỷ trọng tín hiệu, học lại mỗi 13 tuần như lúc nghiên cứu; lưu để soi lại được."""
    path = folder / "signal_weights.csv"
    names = [f"{a}.{b}" for a, b in keys]
    old = pd.read_csv(path, parse_dates=["fitted"]) if path.exists() else pd.DataFrame(columns=["fitted", "signal", "weight"])
    if len(old) and (last - old["fitted"].max()).days < 7 * combine.REFIT:
        w = old[old["fitted"] == old["fitted"].max()].set_index("signal")["weight"]
        if set(w.index) == set(names):
            return w[names].to_numpy()
    w = combine.RULES[METHOD](s[:-1], np.array([k[0] for k in keys]))
    w = w / np.abs(w).sum()
    new = pd.DataFrame({"fitted": last, "signal": names, "weight": np.round(w, 8)})
    path.parent.mkdir(parents=True, exist_ok=True)
    (pd.concat([old, new]) if len(old) else new).to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return new["weight"].to_numpy()


def path_of(book, table, returns, cost, model=None):
    """Có `model` thì thêm cột đóng góp theo nguồn của mỗi phiên. Lãi ngày của một sổ từ danh sách quyết định. Trả (DataFrame date, ret, nav, turnover; tỷ trọng cuối; quyết định chưa khớp)."""
    r = np.nan_to_num(returns.to_numpy(float))
    index, columns = returns.index, returns.columns
    plan = {}
    for day, g in table[table["book"] == book].groupby("decided"):
        plan[index.searchsorted(day, side="right")] = g.set_index("symbol")["weight"].astype(float).reindex(columns).fillna(0).to_numpy()
    h, rows, nav, owed = np.zeros(len(columns)), [], 1.0, 0.0
    if not plan:
        return pd.DataFrame(columns=["ret", "nav", "turnover"]), h, None
    parts, names = [], attribution.group_names(model.e) if model else []
    for t in range(min(plan), len(index)):
        pnl = float(h @ r[t])
        if model is not None:
            w = max(np.searchsorted(model.e.at, t, side="left") - 1, 0)
            f = model.f.to_numpy()[t]
            part = (h @ model.e.x[w].astype(float)) * f if np.isfinite(f).all() else np.zeros(len(f))
            parts.append([*part, pnl - part.sum()])
        borrow = -h[h < 0].sum() * optimize.BORROW / 252
        ret = pnl - owed * cost - borrow
        nav *= 1 + ret
        h = h * (1 + r[t]) / (1 + pnl)
        owed = 0.0
        if t in plan:  # khớp ở giá đóng cửa phiên t, phí tính vào phiên sau
            owed = float(np.abs(plan[t] - h).sum())
            h = plan[t].copy()
        if t > min(plan):
            rows.append((index[t], ret, nav, owed))
    waiting = max(plan) if max(plan) >= len(index) else None
    out = pd.DataFrame(rows, columns=["date", "ret", "nav", "turnover"]).set_index("date")
    if model is not None:
        out.attrs["parts"] = pd.DataFrame(parts[1:], columns=names).T.groupby(level=0, sort=False).sum().T.sum()
    return out, h, waiting


def record(folder, table, returns, cost, model=None):
    """Thêm các phiên chưa có vào sổ. Trả (đường lãi, tỷ trọng, cảnh báo định giá lại)."""
    rows = ledger.read(folder / "ledger.csv")
    items, paths, held, warn = [], {}, {}, []
    for book in BOOKS:
        path, h, waiting = path_of(book, table, returns, cost, model)
        old = [(r["date"], float(r["value"]), float(r["nav"])) for r in rows if r["kind"] == "day" and r["book"] == book]
        seen = {d for d, *_ in old}
        nav = old[-1][2] if old else 1.0
        for d, ret, _ in old:
            now = path["ret"].get(pd.Timestamp(d))
            if now is not None and abs(now - ret) > DRIFT:
                warn.append(f"{BOOKS[book]} ngày {pd.Timestamp(d):%d/%m/%Y}: đã ghi {ret:+.2%}, tính lại {now:+.2%} (giá nguồn đã đổi, sổ giữ số cũ)")
        last = max(seen) if seen else ""
        for d, r in path["ret"].items():
            key = f"{d:%Y-%m-%d}"
            if key > last:
                nav *= 1 + r
                items.append({"kind": "day", "date": key, "book": book, "value": f"{r:.8f}", "nav": f"{nav:.8f}"})
        paths[book], held[book] = path, (h, waiting)
    if items:
        ledger.append(folder / "ledger.csv", sorted(items, key=lambda x: x["date"]))
    return paths, held, warn


def decide(d, model, last, table, held, folder):
    """Tính và ghi quyết định của ba sổ cho phiên cuối. Trả bảng quyết định mới."""
    e, w, n = model.e, len(model.weeks) - 1, len(model.e.sectors)
    fund = d.fund
    keys, z, fwd = combine.panel(d, fund, model, WEEKS)
    s = combine.streams(z, fwd)
    weight = signal_weights(s, keys, last, folder)
    score = combine.scores(z[-combine.SMOOTH:], np.tile(weight, (combine.SMOOTH, 1)))[-1]
    x, f, spec = model.at(w)
    k, cost = e.member[w] & np.isfinite(spec), simulate.unit_cost()
    out = {}
    core_now = held["core"][0]
    if new_quarter(last, table):
        cap = pd.Series(np.where(e.member[w], e.cap[w], np.nan), d.columns).dropna()
        core_now = out["core"] = simulate.core.weights(simulate.core.one_per_company(cap, simulate.issuers())).reindex(d.columns).fillna(0).to_numpy()
    out["lo"], a = optimize.long_only(score, held["lo"][0], core_now, k, x, f, spec, e.names, n, cost)
    out["ls"], b = optimize.long_short(score, held["ls"][0], k, x, f, spec, e.names, n, cost)
    if "failed" in (a, b):
        raise RuntimeError(f"bộ tối ưu không giải được (chỉ mua: {a}, mua/bán khống: {b}); không ghi quyết định")
    parts, seals = [], []
    for book in BOOKS:
        if book not in out:
            continue
        h = pd.Series(np.round(out[book], 6), d.columns)
        h = h[h != 0]
        parts.append(pd.DataFrame({"decided": last, "book": book, "symbol": h.index, "weight": h.to_numpy()}))
        seals.append({"kind": "decision", "date": f"{last:%Y-%m-%d}", "book": book, "value": ledger.weights_digest(h.to_dict()),
                      "note": f"{len(h)} mã"})
    new = pd.concat(parts, ignore_index=True)
    path = folder / "decisions.csv"
    new.to_csv(path, mode="a", header=not path.exists(), index=False, date_format="%Y-%m-%d", float_format="%.6f", lineterminator="\n")
    ledger.append(folder / "ledger.csv", seals)
    top = pd.Series(score, d.columns)[k]
    top.rename("score").rename_axis("symbol").sort_values(ascending=False).to_csv(folder / "scores_latest.csv", float_format="%.4f", lineterminator="\n")
    return new


def risk_of(h, model):
    """Bức ảnh rủi ro của một danh mục ở phiên cuối."""
    w = len(model.weeks) - 1
    x, f, s = model.at(w)
    split, vol = attribution.risk_split(h, x, f, s, model.e)
    b = h @ x
    return {"vol": vol, "split": split, "exposure": pd.Series(b, model.names), "gross": float(np.abs(h).sum()), "net": float(h.sum()),
            "names": int((h != 0).sum())}


def compute(update=True, folder=TRACK, today=None):
    notes = []
    check(folder)
    if update:
        done = feed.prices()
        if done["skipped"]:
            notes.append("Mã không nối được giá: " + "; ".join(f"{s} ({why})" for s, why in done["skipped"].items()))
    d = base.load(live=True, since=SINCE)
    last = d.index[-1]
    table = decisions(folder)
    age = feed.ages(last)
    if update and age["vốn hóa"] >= 7:
        try:
            print("hỏi lại SEC:", feed.filings(), "mã", flush=True)
            d = base.load(live=True, since=SINCE)
            age = feed.ages(last)
        except Exception as error:  # SEC lỗi không được làm mất phần định giá hằng ngày
            notes.append(f"Chưa lấy được hồ sơ SEC mới ({type(error).__name__}); phần tài chính dùng số cũ.")
    late = missed_periods("stocks", last, (today or pd.Timestamp.now("UTC").tz_localize(None)).normalize())
    d.fund = base.fundamentals(d)
    model = risk_model.RiskModel(d, d.fund, last=70)
    returns, cost = d.ret, simulate.unit_cost()
    paths, held, warn = record(folder, table, returns, cost, model)
    decided = False
    if late > 0:
        notes.append(f"Dữ liệu mới tới {last:%d/%m/%Y}, thiếu {late} phiên: không ra quyết định mới.")
    elif due(last, table):
        decide(d, model, last, table, held, folder)
        table, decided = decisions(folder), True
    return {"d": d, "model": model, "last": last, "paths": paths, "held": held, "table": table, "notes": notes + warn, "ages": age,
            "decided": decided, "rows": check(folder)}


def run(update=True):
    from report import hang_ngay
    state = compute(update)
    path = hang_ngay.build(state)
    for book, name in BOOKS.items():
        p = state["paths"][book]
        print(f"  {name}: " + (f"{p['nav'].iloc[-1] - 1:+.2%} sau {len(p)} phiên" if len(p) else "chưa có phiên nào sau khi khớp"))
    for n in state["notes"]:
        print("  Lưu ý:", n)
    print(f"Dữ liệu tới {state['last']:%d/%m/%Y}; sổ nguyên vẹn, {state['rows']} dòng. Trang: {path}")
    return 0
