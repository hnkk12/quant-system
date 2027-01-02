"""L3a: dự báo phương sai trung bình 22 phiên tới (SPY, từng mã lớn, lõi 50).

    python -m lab.bien_dong_l3a tim            chạy mọi cấu hình trên đoạn TÌM
    LSTM: code đã bỏ cùng torch; kết quả còn trong report/lab/bien-dong
    python -m lab.bien_dong_l3a khoa           khóa cấu hình tốt nhất mỗi họ, chỉ đọc kết quả TÌM
    python -m lab.bien_dong_l3a kiem           mở đoạn KIỂM một lần cho các cấu hình đã khóa (và LSTM với tham số kiem)
    python -m lab.bien_dong_l3a cham           chấm KIỂM, ghi CSV

Chốt trước khi chạy:
- Mục tiêu: trung bình r^2 của 22 phiên sau ngày dự báo, r theo adj_close. Mẫu học tại ngày i chỉ gồm mẫu có kỳ đích kết thúc <= i.
- Mốc `har`: đúng hồi quy của portfolio.har. Mọi mô hình (cả mốc) bị kẹp trong [nhỏ nhất, lớn nhất] của mục tiêu đã thấy
  ở chính chuỗi đó, tối thiểu 1e-6. `har_web` là bản web hiện tại, chỉ có sàn 1e-6.
- VIX: giá trị cuối cùng có available < ngày dự báo.
- Đoạn: TÌM tới 2017 (SPY từ 2005 cho mô hình tuyến tính; mẫu chung mọi mô hình từ 2008 vì giá cổ phiếu bắt đầu 2005
  và cần 750 mẫu; lõi 50 từ 4/2011 vì bảng vốn hóa). Kỳ đích của TÌM kết thúc trước 2018. KIỂM 2018-23/12/2024.
- Khóa mỗi họ một cấu hình: tỷ số QLIKE so `har` trung bình ba nhóm (SPY, cổ phiếu, lõi 50) nhỏ nhất trên TÌM. Bản đề cử là
  họ có tỷ số nhỏ nhất trên TÌM. `avg` = trung bình cộng phương sai của `har` và các họ đã khóa.
- Diebold-Mariano: chênh QLIKE gom trung bình theo ngày, Newey-West trễ 44; thêm bản lấy cách 22 phiên (đủ 22 điểm bắt đầu).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student

from data import io
from data.config import ROOT, data_dir
from evaluation import methods as M
from lab.bien_dong import FLOOR, MIN_OBS, gjr_filter, gjr_mean, gjr_params
from portfolio import core

H, LAG = 22, 44
SPLIT = pd.Timestamp("2018-01-01")
OUT, TMP = ROOT / "report" / "lab" / "bien-dong", ROOT / ".cache" / "lab_bien-dong"
LINEAR = {  # tên: (họ, có lấy log không, cột)
    "har": ("har", False, ["d", "w", "m"]),
    "loghar_r": ("loghar", True, ["lw", "lm", "lq", "jump"]),
    "loghar_g": ("loghar", True, ["lg1", "lg5", "lg22", "lm", "lq"]),
    "lev_level": ("harlev", False, ["d", "w", "m", "dn", "wn", "mn"]),
    "lev_log": ("harlev", True, ["lw", "lm", "lq", "jump", "nw", "nm", "fall"]),
    "lev_log_g": ("harlev", True, ["lg1", "lg5", "lg22", "lm", "lq", "nw", "nm", "fall"]),
    "vix_level": ("harvix", False, ["d", "w", "m", "vix"]),
    "vix_log": ("harvix", True, ["lw", "lm", "lq", "jump", "lvix"]),
    "vix_log_g": ("harvix", True, ["lg1", "lg5", "lg22", "lm", "lq", "lvix"]),
    "vix_log_g_lev": ("harvix", True, ["lg1", "lg5", "lg22", "lm", "lq", "nw", "nm", "fall", "lvix"]),
}
GJR = {"gjr_all": None, "gjr_1000": 1000}
BASIC = ["lw", "lm", "lq", "ly", "jump", "nw", "nm", "fall", "ret252"]
FULL = BASIC + ["lg1", "lg5", "lg22", "lvix", "dvix", "mw", "mm", "index"]
LGB = {"lgb_r_7": (BASIC, 7), "lgb_r_31": (BASIC, 31), "lgb_f_7": (FULL, 7), "lgb_f_31": (FULL, 31)}
LSTM = ("lstm_r", "lstm_f")
FAMILY = {**{k: v[0] for k, v in LINEAR.items()}, **{k: "gjr" for k in GJR}, **{k: "lgb" for k in LGB}, **{k: "lstm" for k in LSTM}}


# ---------- dữ liệu
def vix():
    m = pd.read_parquet(data_dir() / "processed" / "multi" / "macro.parquet")
    m = m[(m["series"] == "VIXCLS") & (m["available"] < io.holdout_start())]
    return m.sort_values("available").set_index("available")["value"]


def before(series, dates):
    """Giá trị cuối cùng có mốc < ngày (chặt)."""
    i = series.index.searchsorted(pd.DatetimeIndex(dates), side="left") - 1
    return pd.Series(np.where(i >= 0, series.to_numpy()[np.maximum(i, 0)], np.nan), pd.DatetimeIndex(dates))


def garman_klass(p):
    hl, co = np.log(p["high"] / p["low"]), np.log(p["close"] / p["open"])
    return (0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2).clip(lower=0)


def spy(start="1993-01-29"):
    p = pd.read_parquet(data_dir() / "processed" / "multi" / "prices.parquet", filters=[("symbol", "==", "SPY")])
    p = p[(p["date"] < io.holdout_start()) & (p["date"] >= start)].set_index("date").sort_index()
    return pd.DataFrame({"r": p["adj_close"].pct_change(), "g": garman_klass(p)}).iloc[1:]


def core_targets(p, members, wide):
    """{cuối quý: tỷ trọng lõi 50 đúng thời điểm}, như n7."""
    who = M.table("issuers").drop_duplicates("symbol").set_index("symbol")["cik"].to_dict()
    caps = M.table("mcap").dropna(subset=["market_cap"])
    caps = {d: g.set_index("symbol")["market_cap"] for d, g in caps[caps["date"] < io.holdout_start()].groupby("date")}
    stamps, out = pd.DatetimeIndex(sorted(caps)), {}
    for d in pd.date_range("2011-03-31", wide.index[-1], freq="QE"):
        d = M.last_day(wide.index, d)
        c = caps[M.last_day(stamps, d)]
        out[d] = core.weights(core.one_per_company(c[c.index.isin(members.at(d) & set(wide.columns))], who))
    return out


def held(wide, w):
    """Lãi ngày của tỷ trọng w cố định trên toàn lịch sử; ngày mã nào chưa có giá thì chia lại cho mã còn lại."""
    x = wide[w.index]
    have = x.notna().mul(w, axis=1).sum(axis=1)
    r = (x.fillna(0) * w).sum(axis=1) / have.where(have > 0.5)
    return r.dropna()


def build():
    """series: {(nhóm, tên): (DataFrame r,g; ngày cần dự báo)}; pool: chuỗi để học cho LightGBM, LSTM."""
    p = M.prices(("date", "symbol", "open", "high", "low", "close", "adj_close", "volume"))
    p["g"] = garman_klass(p)
    members = M.Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None).astype("float64")
    g = p.pivot(index="date", columns="symbol", values="g")
    market = spy()
    series = {("spy", "SPY"): (market, market.index[market.index >= "2005-01-01"])}
    chosen = {}
    for year in range(2008, 2025):
        for s in M.liquid(p, members, M.last_day(wide.index, pd.Timestamp(f"{year}-01-01")), 60):
            chosen.setdefault(s, []).append(year)
    for s, years in chosen.items():
        x = pd.DataFrame({"r": wide[s], "g": g[s]}).dropna()
        series[("stock", s)] = (x, x.index[x.index.year.isin(years)])
    weights = core_targets(p, members, wide)
    days = sorted(weights)
    for k, d in enumerate(days):
        r = held(wide, weights[d])
        ratio = (r ** 2).rolling(252).mean() / (market["r"].reindex(r.index) ** 2).rolling(252).mean()
        x = pd.DataFrame({"r": r, "g": market["g"].reindex(r.index) * ratio})
        end = days[k + 1] if k + 1 < len(days) else r.index[-1] + pd.Timedelta(days=1)
        series[("core", f"{d:%Y-%m-%d}")] = (x, r.index[(r.index >= d) & (r.index < end)])
    m = members.m
    pool = {}
    for s in wide.columns:
        inside = np.zeros(len(wide), bool)
        for a, b in m.loc[m["symbol"] == s, ["start_date", "end_date"]].itertuples(index=False):
            inside |= np.asarray((wide.index >= a) & ((wide.index < b) if pd.notna(b) else True))
        x = pd.DataFrame({"r": wide[s], "g": g[s]}).dropna()
        if inside.any() and len(x) > 300:
            pool[s] = (x, x.index[inside[wide.index.get_indexer(x.index)]])
    member = {s: d for s, (_, d) in pool.items()}
    pool["SPY"] = (market, market.index)
    for sector, names in pd.Series(members.sectors).groupby(members.sectors).groups.items():
        names = [s for s in names if s in member]
        if len(names) < 10:
            continue
        mask = pd.DataFrame({s: pd.Series(True, member[s]) for s in names}).reindex(wide.index).notna()
        r = wide[names].where(mask).mean(axis=1).dropna()
        ratio = (r ** 2).rolling(252).mean() / (market["r"].reindex(r.index) ** 2).rolling(252).mean()
        pool[f"#{sector}"] = (pd.DataFrame({"r": r, "g": market["g"].reindex(r.index) * ratio}), r.index)
    return series, pool, market, weights


# ---------- đặc trưng
def features(x, vol_index, market, index=False):
    r, v = x["r"], x["r"] ** 2
    neg = v.where(r < 0, 0.0)
    f = pd.DataFrame({"d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean(), "q": v.rolling(66).mean(),
                      "y": v.rolling(252).mean(), "dn": neg, "wn": neg.rolling(5).mean(), "mn": neg.rolling(22).mean()})
    low = 0.01 * f["y"] + 1e-9  # chặn log của số 0
    for a in "wmqy":
        f["l" + a] = np.log(f[a] + low)
    f["jump"] = f["d"] / (f["w"] + low)
    f["nw"], f["nm"] = f["wn"] / (f["w"] + low), f["mn"] / (f["m"] + low)
    f["fall"] = r.rolling(22).sum().clip(upper=0) / np.sqrt(22 * (f["m"] + low))
    f["ret252"] = r.rolling(252).sum()
    for a, n in (("lg1", 1), ("lg5", 5), ("lg22", 22)):
        f[a] = np.log(x["g"].rolling(n).mean() + low)
    level = before(vol_index, f.index)
    f["vix"] = (level / 100) ** 2 / 252
    f["lvix"] = np.log(f["vix"])
    f["dvix"] = f["lvix"] - np.log((before(vol_index.rolling(22).mean(), f.index) / 100) ** 2 / 252)
    mv = market["r"] ** 2
    f["mw"], f["mm"] = np.log(mv.rolling(5).mean()).reindex(f.index), np.log(mv.rolling(22).mean()).reindex(f.index)
    f["index"] = float(index)
    f["target"] = v.rolling(H).mean().shift(-H)
    return f


def bounds(target, horizon=H):
    """[nhỏ nhất, lớn nhất] của mục tiêu đã biết đủ tại từng ngày."""
    known = target.shift(horizon)
    return known.cummin().clip(lower=FLOOR), known.cummax().clip(lower=FLOOR)


def clip(pred, target, horizon=H):
    low, high = bounds(target, horizon)
    return pred.clip(lower=low.reindex(pred.index), upper=high.reindex(pred.index))


def regress(f, columns, log, horizon=H, min_obs=MIN_OBS):
    """Hồi quy cửa sổ mở rộng tại mọi ngày; dự báo ngày i dùng mẫu j <= i - horizon."""
    x = np.column_stack([np.ones(len(f)), f[columns].to_numpy()])
    y = f["target"].to_numpy()
    y = np.log(np.maximum(y, FLOOR)) if log else y * 1e4
    if not log:
        x[:, 1:] *= 1e4
    good = np.isfinite(x).all(axis=1)
    use = good & np.isfinite(y)
    a, b = np.where(use[:, None], x, 0.0), np.where(use, y, 0.0)

    def known(z):
        out = np.zeros_like(z)
        out[horizon:] = np.cumsum(z, axis=0)[:-horizon]
        return out

    n, xx, xy, yy = known(use.astype(float)), known(a[:, :, None] * a[:, None, :]), known(a * b[:, None]), known(b * b)
    ok = good & (n >= min_obs)
    out = np.full(len(f), np.nan)
    if ok.any():
        ridge = 1e-10 * np.trace(xx[ok], axis1=1, axis2=2)[:, None, None] * np.eye(x.shape[1])
        coef = np.linalg.solve(xx[ok] + ridge, xy[ok][:, :, None])[:, :, 0]
        fit = (x[ok] * coef).sum(axis=1)
        if log:
            noise = np.maximum(yy[ok] - (coef * xy[ok]).sum(axis=1), 0) / (n[ok] - x.shape[1])
            out[ok] = np.exp(fit + noise / 2)
        else:
            out[ok] = fit / 1e4
    return pd.Series(out, f.index)


def gjr_job(r, days, window, yearly=True):
    """Ước lượng lại mỗi năm (hoặc một lần cho danh mục quý) bằng dữ liệu tới trước kỳ dự báo."""
    out = []
    for _, part in pd.Series(days, days).groupby(days.year if yearly else np.zeros(len(days))):
        past = r[r.index < part.iloc[0]]
        if len(past) < MIN_OBS:
            continue
        past = past.iloc[-window:] if window else past
        params = gjr_params(past)
        seen = r[(r.index >= past.index[0]) & (r.index <= part.iloc[-1])]
        out.append(pd.Series(gjr_mean(gjr_filter(seen, params), params, H), seen.index).reindex(part.index))
    return pd.concat(out) if out else pd.Series(dtype=float)


def phase_mask(index, target_end, phase):
    """TÌM: kỳ đích kết thúc trước SPLIT. KIỂM: ngày dự báo từ SPLIT."""
    return np.asarray(target_end < SPLIT) if phase == "tim" else np.asarray(index >= SPLIT)


# ---------- chạy
def pack(name, preds):
    """preds: {(nhóm, tên): Series} -> bảng dài."""
    rows = [pd.DataFrame({"date": s.index, "scope": k[0], "symbol": k[1], "pred": s.to_numpy()}) for k, s in preds.items() if len(s)]
    return pd.concat(rows, ignore_index=True).assign(model=name)


def ends(index):
    """Ngày kết thúc kỳ đích của từng ngày."""
    return pd.Series(index, index).shift(-H)


def lgb_table(pool, vol_index, market, step=5):
    parts = []
    for k, (s, (x, inside)) in enumerate(sorted(pool.items())):
        idx = s == "SPY" or s.startswith("#")
        f = features(x, vol_index, market, idx)
        f["end"] = ends(f.index)
        f = f[f.index.isin(inside)].iloc[k % step::step].dropna(subset=["target", "y", "lvix", "end"])
        f = f[(f["target"] > 0) & (f["y"] > 1e-7)]
        parts.append(f[[*FULL, "target", "y", "end"]].astype({c: "float32" for c in FULL}).assign(weight=20.0 if idx else 1.0))
    return pd.concat(parts).rename_axis("date").reset_index()


def lgb_models(table, columns, leaves, years):
    import lightgbm as lgb
    out = {}
    for year in years:
        t = table[table["end"] < pd.Timestamp(f"{year}-01-01")]
        model = lgb.LGBMRegressor(objective="gamma", n_estimators=300, learning_rate=0.03, num_leaves=leaves, min_child_samples=500,
                                  subsample=0.5, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10, random_state=0, n_jobs=3, verbose=-1)
        out[year] = model.fit(t[columns], np.maximum(t["target"] / t["y"], 1e-4), sample_weight=t["weight"])
    return out


def run(phase):
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((OUT / "khoa_l3a.json").read_text(encoding="utf-8"))["khoa"] if phase == "kiem" else None
    keep = set(lock.values()) | {"har"} if lock else set(FAMILY)
    start = time.time()
    series, pool, market, _ = build()
    v = vix()
    print(f"dữ liệu {time.time() - start:.0f}s, {len(series)} chuỗi, pool {len(pool)}", flush=True)
    feats, days = {}, {}
    for k, (x, d) in series.items():
        feats[k] = features(x, v, market, k[0] != "stock")
        d = d[phase_mask(d, ends(x.index).reindex(d), phase)]
        days[k] = d
    actual = pack("actual", {k: feats[k]["target"].reindex(days[k]) for k in series}).drop(columns="model").rename(columns={"pred": "actual"})
    actual.to_parquet(TMP / f"actual_{phase}.parquet", index=False)

    def save(name, preds, raw=False):
        done = {k: (s if raw else clip(s, feats[k]["target"])) for k, s in preds.items() if len(s)}
        pack(name, done).to_parquet(TMP / f"pred_{name}_{phase}.parquet", index=False)
        print(f"{name} {time.time() - start:.0f}s", flush=True)

    raw = {}
    for name, (_, log, columns) in LINEAR.items():
        if name in keep:
            full = {k: regress(f, columns, log).reindex(days[k]) for k, f in feats.items()}
            save(name, full)
            if name == "har":
                raw = {k: s.clip(lower=FLOOR) for k, s in full.items()}
    save("har_web", raw, raw=True)
    keys = [k for k in series if len(days[k])]
    for name, window in GJR.items():
        if name in keep:
            got = Parallel(n_jobs=3)(delayed(gjr_job)(series[k][0]["r"], days[k], window, k[0] != "core") for k in keys)
            save(name, dict(zip(keys, got)))
    if keep & set(LGB):
        table = lgb_table(pool, v, market)
        years = range(2008, 2018) if phase == "tim" else range(2018, 2025)
        for name, (columns, leaves) in LGB.items():
            if name in keep:
                models, preds = lgb_models(table, columns, leaves, years), {}
                for k in keys:
                    f = feats[k].reindex(days[k])
                    f = f[f.index.year >= 2008].dropna(subset=["y", "lvix"])
                    preds[k] = pd.concat([pd.Series(models[y].predict(g[columns]) * g["y"].to_numpy(), g.index)
                                          for y, g in f.groupby(f.index.year)]) if len(f) else pd.Series(dtype=float)
                save(name, preds)


# ---------- chấm
def qlike(actual, pred):
    q = actual / pred
    return q - np.log(q) - 1


def load(names, phase):
    a = pd.read_parquet(TMP / f"actual_{phase}.parquet").set_index(["scope", "symbol", "date"])
    for n in names:
        a[n] = pd.read_parquet(TMP / f"pred_{n}_{phase}.parquet").set_index(["scope", "symbol", "date"])["pred"]
    return a[a["actual"] > 0]


def dm(diff, lag=LAG):
    """Chênh thua lỗ theo ngày -> (trung bình, t Newey-West, p hai phía theo Student n-1)."""
    x = np.asarray(diff.dropna(), dtype=float)
    mean, stat = M.newey(x, lag)
    return mean, stat, 2 * student.sf(abs(stat), len(x) - 1)


def apart(diff, step=H):
    """Diebold-Mariano trên kỳ không chồng nhau: p (hai phía) trung vị của `step` điểm bắt đầu, và p của điểm đầu tiên."""
    x = diff.dropna().to_numpy()
    p = []
    for k in range(step):
        z = x[k::step]
        s = z.mean() / (z.std(ddof=1) / np.sqrt(len(z)))
        p.append(2 * student.sf(abs(s), len(z) - 1))
    return float(np.median(p)), p[0], len(x[::step])


def grade(names, phase, since="2008-01-01"):
    """Bảng QLIKE trên mẫu chung mọi mô hình; chuỗi chênh theo ngày."""
    a = load(names, phase).dropna()
    a = a[a.index.get_level_values("date") >= since]
    loss = pd.DataFrame({n: qlike(a["actual"], a[n]) for n in names})
    rows, daily = [], {}
    for scope, g in loss.groupby(level="scope"):
        by = g.groupby(level="date").mean()
        daily[scope] = by
        for n in names:
            row = {"doan": phase, "nhom": scope, "mo_hinh": n, "ho": FAMILY.get(n, "avg" if n == "avg" else "web"), "qlike": by[n].mean(),
                   "ti_so_har": by[n].mean() / by["har"].mean(), "trung_vi": g[n].median(), "so_ngay": len(by), "tu": by.index[0].date(), "den": by.index[-1].date()}
            if n != "har":
                mean, stat, p = dm(by[n] - by["har"])
                mid, first, count = apart(by[n] - by["har"])
                row |= {"chenh": mean, "dm_t": stat, "dm_p": p, "p_khong_chong": mid, "p_khong_chong_dau": first, "so_ky": count}
            rows.append(row)
    return pd.DataFrame(rows), daily


def average(names, phase):
    """`avg`: trung bình cộng phương sai của mốc và các họ đã khóa, ghi như một mô hình."""
    a = load(names, phase).dropna()
    a[names].mean(axis=1).rename("pred").reset_index().assign(model="avg").to_parquet(TMP / f"pred_avg_{phase}.parquet", index=False)


def lock():
    names = [n for n in FAMILY if (TMP / f"pred_{n}_tim.parquet").exists()]
    table, _ = grade([*names, "har_web"], "tim")
    ratio = table[table["mo_hinh"] != "har_web"].groupby("mo_hinh")["ti_so_har"].mean()
    chosen = {f: ratio[[n for n in names if FAMILY[n] == f]].idxmin() for f in dict.fromkeys(FAMILY[n] for n in names) if f != "har"}
    average(["har", *chosen.values()], "tim")
    final, _ = grade(["har", "har_web", *chosen.values(), "avg"], "tim")
    ratio["avg"] = final[final["mo_hinh"] == "avg"]["ti_so_har"].mean()
    best = ratio[[*chosen.values(), "avg"]].idxmin()
    table = pd.concat([table, final[final["mo_hinh"] == "avg"]], ignore_index=True)
    linear, _ = grade([*LINEAR, *GJR, "har_web"], "tim", since="2005-01-01")
    table = pd.concat([table.assign(mau="chung tu 2008"), linear[linear["nhom"] == "spy"].assign(mau="SPY tu 2005")], ignore_index=True)
    table.to_csv(OUT / "qlike_tim.csv", index=False, float_format="%.6f")
    (OUT / "khoa_l3a.json").write_text(json.dumps({"khoa": chosen, "de_cu": best, "ti_so_tim": ratio.round(5).to_dict()},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print(table.pivot_table(index="mo_hinh", columns=["mau", "nhom"], values="qlike").round(4).to_string())
    print(ratio.sort_values().round(4).to_string(), "\n", chosen, "\nđề cử:", best)


def final():
    from statsmodels.stats.multitest import multipletests
    chosen = json.loads((OUT / "khoa_l3a.json").read_text(encoding="utf-8"))
    names = list(chosen["khoa"].values())
    average(["har", *names], "kiem")
    names = ["har", "har_web", *names, "avg"]
    table, daily = grade(names, "kiem")
    rest = ~table["mo_hinh"].isin(["har", "har_web"])
    table.loc[rest, "p_holm"] = multipletests(table.loc[rest, "dm_p"], method="holm")[1]
    table["de_cu"] = table["mo_hinh"] == chosen["de_cu"]
    table.to_csv(OUT / "qlike_kiem.csv", index=False, float_format="%.6f")
    old = grade(names, "tim")[1]
    parts = []
    for scope in daily:
        by = pd.concat([old[scope], daily[scope]]).sort_index()
        parts.append(by.groupby(by.index.to_period("M")).mean().rename_axis("thang").reset_index().assign(nhom=scope))
    pd.concat(parts).to_csv(OUT / "qlike_theo_thang.csv", index=False, float_format="%.5f")
    both = pd.concat([load(names, "tim"), load(names, "kiem")]).loc["spy"].droplevel("symbol")
    np.sqrt(both * 252).rename(columns={"actual": "thuc_te"}).sort_index().to_csv(OUT / "sp500_du_bao.csv", float_format="%.4f")
    print(table[["nhom", "mo_hinh", "qlike", "ti_so_har", "trung_vi", "dm_t", "dm_p", "p_holm", "p_khong_chong", "p_khong_chong_dau", "so_ngay", "so_ky"]].round(4).to_string())
    print("đề cử:", chosen["de_cu"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"khoa": lock, "cham": final}.get(sys.argv[1], lambda: run(sys.argv[1]))()
