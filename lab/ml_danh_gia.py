"""L2, phần đánh giá: IC, danh mục 50 công ty lớn nghiêng theo điểm, hai phép thử giả, khóa và mở đoạn KIỂM một lần.

`python -m lab.ml_danh_gia gia | gia_lap | suc_manh | tim | khoa | kiem`
"""
import json
import sys

import numpy as np
import pandas as pd

from data import io
from evaluation import methods as m
from evaluation.statistics import bootstrap_sharpe
from lab import ml as hs
from lab.ml_hoc import GRID, path
from portfolio import core

K = np.log(2)
LAG = {1: 1, 3: 3}  # trễ Newey-West như evaluation.methods
WINDOW = {"tim": (hs.TIM, None, m.SPLIT), "kiem": (hs.KIEM, m.SPLIT, None)}
KINDS = list(GRID)


# ---------- điểm
def seed_scores(mode, kind, config, years, seeds=5):
    """{seed: bảng date, symbol, p1, p3 đã đổi thành hạng từng ngày}; thiếu năm nào thì bỏ cả seed đó."""
    out = {}
    for s in range(seeds):
        files = [path(mode, kind, config, s, y) for y in years]
        if all(f.exists() for f in files):
            t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            t[["p1", "p3"]] = t.groupby("date")[["p1", "p3"]].transform(hs.centered_rank)
            out[s] = t[["date", "symbol", "p1", "p3"]]
    return out


def average(tables):
    """Trung bình hạng rồi xếp hạng lại."""
    t = pd.concat(tables).groupby(["date", "symbol"], as_index=False)[["p1", "p3"]].mean()
    t[["p1", "p3"]] = t.groupby("date")[["p1", "p3"]].transform(hs.centered_rank)
    return t


# ---------- IC
def ic(scores, d, k, inside=None, target=None):
    """Rank IC mỗi tháng của p{k} với y{k} (hoặc `target`); `inside`: {ngày: danh sách mã}."""
    target = target or f"y{k}"
    t = scores.merge(d[["date", "symbol", target]], on=["date", "symbol"]).dropna(subset=[target])
    out = {}
    for day, g in t.groupby("date"):
        if inside is not None:
            g = g[g["symbol"].isin(inside[day])]
        out[day] = g[f"p{k}"].rank().corr(g[target].rank())
    return pd.Series(out, dtype=float)


# ---------- danh mục
class Core:
    """50 công ty lớn đúng ngày và danh mục nghiêng."""

    def __init__(self):
        self.members = m.Members()
        p = m.prices(("date", "symbol", "adj_close"))
        self.wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
        self.who = m.table("issuers").drop_duplicates("symbol").set_index("symbol")["cik"].to_dict()
        caps = m.table("mcap").dropna(subset=["market_cap"])
        caps = caps[(caps["date"] < io.holdout_start()) & (caps["date"] >= "2010-12-01")]
        self.caps = {}
        for day, g in caps.groupby("date"):
            c = g.set_index("symbol")["market_cap"]
            self.caps[day] = core.one_per_company(c[c.index.isin(self.members.at(day) & set(self.wide.columns))], self.who)

    def names(self, day, n=core.SIZE):
        return self.caps[day].nlargest(n).index

    def weights(self, day, score=None, k=K, limit=core.LIMIT, n=core.SIZE):
        """score: Series {mã: điểm}. Tỷ trọng ∝ vốn hóa * exp(k*z), z trải đều -1..1 theo hạng trong n mã."""
        caps = self.caps[day].nlargest(n)
        if score is not None:
            s = score.reindex(caps.index)
            z = (2 * (s.rank() - 1) / max(s.notna().sum() - 1, 1) - 1).fillna(0)
            caps = caps * np.exp(k * z)
        return core.weights(caps, limit, n)

    def curve(self, days, table=None, column=None, fee=m.FEE, lag=0, stop=None, **kw):
        """Lãi ngày sau phí; table None: lõi không nghiêng. lag: trễ thêm số phiên."""
        wide = self.wide if stop is None else self.wide[self.wide.index < stop]
        by = {} if table is None else {d: g.set_index("symbol")[column] for d, g in table[table["date"].isin(days)].groupby("date")}
        targets = {}
        for day in days:
            at = wide.index.get_loc(day) + lag
            if at + 2 < len(wide):
                targets[wide.index[at]] = self.weights(day, by[day] if table is not None else None, **kw)
        return m.simulate(targets, wide, fee)


def balance_days(dates, k):
    dates = pd.DatetimeIndex(sorted(set(dates)))
    return dates if k == 1 else dates[dates.month.isin([3, 6, 9, 12])]


def compare(c, table, horizon, window, rf, **kw):
    """(dòng số, đường nghiêng, đường lõi)."""
    days, stop = balance_days(table["date"], horizon), WINDOW[window][2]
    plain = {x: v for x, v in kw.items() if x not in ("k",)}
    a, b = c.curve(days, table, f"p{horizon}", stop=stop, **kw), c.curve(days, stop=stop, **plain)
    boot, s, s0 = bootstrap_sharpe(a, 252, b), m.score(a, rf), m.score(b, rf)
    return {**s, **{f"{x}_loi": v for x, v in s0.items()}, "lech_sharpe": s["sharpe"] - s0["sharpe"], "lech_cagr": s["cagr"] - s0["cagr"],
            "diff_low": boot["diff_low"], "diff_high": boot["diff_high"], "p": boot["p_diff_le_0"],
            "lech_bam": float((a - b).std() * np.sqrt(252))}, a, b


def evaluate(name, table, k, window, d, c, rf, inside, extra=None):
    """Một ứng viên: IC và danh mục ở hai mức phí."""
    lo, hi = WINDOW[window][1:]
    ends = d.drop_duplicates("date").set_index("date")[f"end{k}"]
    inwin = lambda s: s[(ends[s.index] < hi).to_numpy()] if hi is not None else s
    full, big = inwin(ic(table, d, k)), inwin(ic(table, d, k, inside))
    raw = inwin(ic(table, d, k, target=f"fwd{k}"))
    row = {"name": name, "horizon": k, "window": window, "thang": len(full)}
    for tag, s in (("", full), ("_50", big), ("_tho", raw)):
        row[f"ic{tag}"], row[f"t{tag}"] = m.newey(s, LAG[k])
    row["ic_duong"] = float((full > 0).mean())
    stats, a, b = compare(c, table, k, window, rf)
    double = compare(c, table, k, window, rf, fee=2 * m.FEE)[0]
    row |= stats | {"lech_sharpe_20bps": double["lech_sharpe"], "lech_cagr_20bps": double["lech_cagr"], "sharpe_20bps": double["sharpe"],
                    "cagr_20bps": double["cagr"], "max_drawdown_20bps": double["max_drawdown"]}
    return row | (extra or {}), full, big, a, b


# ---------- ghi sổ
def append(file, rows, key):
    f = hs.OUT / file
    new = pd.DataFrame(rows)
    if f.exists():
        new = pd.concat([pd.read_csv(f, parse_dates=["date"] if "date" in new else None), new], ignore_index=True)
    new.drop_duplicates(key, keep="last").to_csv(f, index=False, float_format="%.6f")


def log_trial(rows, note=""):
    out = []
    for r in rows:
        for fee in (10, 20):
            tail = "" if fee == 10 else "_20bps"
            out.append({"name": f"L2-{r['name']}-{r['horizon']}t", "config": f"k=ln2, trần 10%, phí {fee} bps", "window": r["window"],
                        **{x: r[x + tail] for x in ("sharpe", "cagr", "max_drawdown")},
                        "ghi_chu": f"{note} IC {r['ic']:.4f} (t {r['t']:.2f}); lệch Sharpe so lõi 50 {r['lech_sharpe' + tail]:+.3f}"})
    append("trials.csv", out, ["name", "config", "window"])


def context():
    d, _ = hs.load()
    c = Core()
    inside = {day: set(c.names(day)) for day in c.caps if (d["date"] == day).any()}
    return d, c, inside, m.french()["rf"]


def ic_rows(model, seed, window, k, scope, s):
    return [{"model": model, "seed": seed, "window": window, "date": day, "ic": v, "ky_thang": k, "pham_vi": scope} for day, v in s.items()]


# ---------- các bước
def fake_step():
    """Xáo và cài: IC trên nhãn giả; danh mục trên lãi giả theo kỳ, thêm danh mục trên giá thật với điểm học từ nhãn xáo."""
    from lab.ml_hoc import world
    _, c, inside, rf = context()
    rows = []
    for mode in ("xao", "cai"):
        d, seq = world(mode)
        tables = {kind: average(t.values()) for kind in KINDS if (t := seed_scores(mode, kind, "A", hs.TIM))}
        tables["trung_binh"] = average(tables.values())
        if mode == "cai":
            s = hs.hidden_signal(d, seq)
            base = d[["date", "symbol"]].assign(p1=s, p3=s)
            tables["tin_hieu_an"] = base[base["date"].isin(tables["ridge"]["date"])]
        for name, t in tables.items():
            for k in hs.HORIZONS:
                ends = d.drop_duplicates("date").set_index("date")[f"end{k}"]
                cut = lambda s: s[(ends[s.index] < m.SPLIT).to_numpy()]
                full, big = cut(ic(t, d, k)), cut(ic(t, d, k, inside))
                row = {"the_gioi": mode, "model": name, "ky_thang": k, "thang": len(full)}
                row["ic"], row["t"] = m.newey(full, LAG[k])
                row["ic_50"], row["t_50"] = m.newey(big, LAG[k])
                gap = period_gap(c, t, d, k)
                gap = gap[(ends[gap.index] < m.SPLIT).to_numpy()]
                row["lech_lai_nam"], row["t_lech"] = gap.mean() * 12 / k, m.newey(gap, 1)[1]
                if mode == "xao":
                    x = compare(c, t, k, "tim", rf)[0]
                    row |= {"lech_sharpe_gia_that": x["lech_sharpe"], "p": x["p"]}
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(hs.OUT / "phep_thu_gia.csv", index=False, float_format="%.6f")
    print(out.round(4).to_string())


def repeat_step():
    """Nhiều lần gieo: IC trung bình có quanh 0 (xáo) và dương (cài) không; mỗi lần gieo là một quan sát độc lập."""
    from lab.ml_hoc import world
    _, c, inside, _ = context()
    rows = []
    for folder in sorted((hs.CACHE / "du_doan").iterdir()):
        mode = folder.name
        if mode == "that" or not mode[3:]:
            continue
        d, _ = world(mode)
        for kind in KINDS:
            s = seed_scores(mode, kind, "A", hs.TIM, 1)
            if not s:
                continue
            for k in hs.HORIZONS:
                ends = d.drop_duplicates("date").set_index("date")[f"end{k}"]
                x, g = ic(s[0], d, k), period_gap(c, s[0], d, k)
                x, g = x[(ends[x.index] < m.SPLIT).to_numpy()], g[(ends[g.index] < m.SPLIT).to_numpy()]
                rows.append({"the_gioi": mode[:3], "lan": int(mode[3:]), "model": kind, "ky_thang": k, "ic": x.mean(), "t": m.newey(x, LAG[k])[1],
                             "lech_lai_nam": g.mean() * 12 / k})
    t = pd.DataFrame(rows)
    t.to_csv(hs.OUT / "phep_thu_gia_lap.csv", index=False, float_format="%.6f")
    g = t.groupby(["the_gioi", "model", "ky_thang"])
    out = pd.DataFrame({"lan": g.size(), "ic_tb": g["ic"].mean(), "t_qua_cac_lan": g["ic"].mean() / (g["ic"].std() / np.sqrt(g.size())),
                        "ti_le_|t|>2": g["t"].apply(lambda v: (v.abs() > 2).mean()), "ti_le_t>2": g["t"].apply(lambda v: (v > 2).mean()),
                        "lech_lai_nam": g["lech_lai_nam"].mean(), "t_lech_lai": g["lech_lai_nam"].mean() / (g["lech_lai_nam"].std() / np.sqrt(g.size()))})
    out.to_csv(hs.OUT / "phep_thu_gia_lap_tom_tat.csv", float_format="%.6f")
    print(out.round(4).to_string())


def period_gap(c, t, d, k):
    """Lãi kỳ của danh mục nghiêng trừ lõi, dùng cột fwd của `d` (chưa phí)."""
    out = {}
    for day in balance_days(t["date"], k):
        r = d[d["date"] == day].set_index("symbol")[f"fwd{k}"]
        a, b = c.weights(day, t[t["date"] == day].set_index("symbol")[f"p{k}"]), c.weights(day)
        out[day] = float((a * r.reindex(a.index)).sum() - (b * r.reindex(b.index)).sum())
    return pd.Series(out)


def power_step(n=100):
    """Nếu có điểm số với IC cho trước TRONG 50 mã lớn thì cách nghiêng này được bao nhiêu? Điểm = lãi thật tương lai + nhiễu,
    cố ý nhìn trước, chỉ để đo sức mạnh phép thử trên đoạn TÌM; không phải chiến lược."""
    from scipy.stats import norm
    d, c, inside, rf = context()
    d = d[(d["date"] >= "2010-12-01") & (d["date"] < "2017-12-01")]
    d = d[[s in inside[day] for day, s in zip(d["date"], d["symbol"])]].reset_index(drop=True)
    rows = []
    for k in hs.HORIZONS:
        true = norm.ppf(d.groupby("date")[f"fwd{k}"].transform(hs.centered_rank) + 0.5)
        days = balance_days(d["date"], k)
        base = c.curve(days, stop=m.SPLIT)
        for level in (0.0, 0.01, 0.03, 0.05, 0.10):
            a = 2 * np.sin(np.pi * level / 6)
            for seed in range(n):
                noise = np.random.default_rng(seed).standard_normal(len(d))
                t = d[["date", "symbol"]].assign(**{f"p{k}": a * np.nan_to_num(true) + np.sqrt(1 - a * a) * noise})
                r = c.curve(days, t, f"p{k}", stop=m.SPLIT)
                x, y = m.score(r, rf), m.score(base, rf)
                rows.append({"ky_thang": k, "ic_that": level, "seed": seed, "lech_sharpe": x["sharpe"] - y["sharpe"], "lech_cagr": x["cagr"] - y["cagr"],
                             "p": bootstrap_sharpe(r, 252, base, n_boot=300)["p_diff_le_0"]})
    out = pd.DataFrame(rows)
    out.to_csv(hs.OUT / "suc_manh.csv", index=False, float_format="%.6f")
    g = out.groupby(["ky_thang", "ic_that"])
    print(pd.DataFrame({"lech_sharpe": g["lech_sharpe"].mean(), "do_lech": g["lech_sharpe"].std(), "lech_cagr": g["lech_cagr"].mean(),
                        "ti_le_p<0,05": g["p"].apply(lambda v: (v < 0.05).mean()), "ti_le_duong": g["lech_sharpe"].apply(lambda v: (v > 0).mean())}).round(4).to_string())


def tables_for(kind, configs, years):
    return {g: seed_scores("that", kind, g, years) for g in configs}


def search_step():
    d, c, inside, rf = context()
    rows, ics = [], []
    chosen, best = {}, {}
    for kind in KINDS:
        for config, seeds in tables_for(kind, GRID[kind], hs.TIM).items():
            if len(seeds) < (1 if kind == "ridge" else 5):
                raise SystemExit(f"thiếu seed: {kind}{config} {list(seeds)}")
            table, got = average(seeds.values()), []
            for k in hs.HORIZONS:
                single = {s: ic(t, d, k) for s, t in seeds.items()}
                r, full, big, *_ = evaluate(f"{kind}{config}", table, k, "tim", d, c, rf, inside)
                keep = full.index
                each = [v[keep].mean() for v in single.values()]
                r |= {"ic_seed_tb": np.mean(each), "ic_seed_lech": np.std(each, ddof=1) if len(each) > 1 else 0.0}
                rows.append(r)
                got.append(r["ic"])
                for s, v in single.items():
                    ics += ic_rows(f"{kind}{config}", s, "tim", k, "toàn", v[keep])
                ics += ic_rows(f"{kind}{config}", "tb", "tim", k, "toàn", full) + ic_rows(f"{kind}{config}", "tb", "tim", k, "50 lớn", big)
            if np.mean(got) > best.get(kind, -np.inf):
                best[kind], chosen[kind] = np.mean(got), (config, table)
    mean = average([t for _, t in chosen.values()])
    for k in hs.HORIZONS:
        r, full, big, *_ = evaluate("trung_binh", mean, k, "tim", d, c, rf, inside)
        rows.append(r)
        ics += ic_rows("trung_binh", "tb", "tim", k, "toàn", full) + ic_rows("trung_binh", "tb", "tim", k, "50 lớn", big)
    out = pd.DataFrame(rows)
    out["chon_cau_hinh"] = [n[:-1] in chosen and chosen[n[:-1]][0] == n[-1] for n in out["name"]]
    out.to_csv(hs.OUT / "tim.csv", index=False, float_format="%.6f")
    append("ic_theo_thang.csv", ics, ["model", "seed", "window", "date", "ky_thang", "pham_vi"])
    log_trial(rows, "TÌM.")
    print(out[["name", "horizon", "ic", "t", "ic_seed_tb", "ic_seed_lech", "ic_50", "t_50", "ic_tho", "sharpe", "sharpe_loi", "lech_sharpe",
               "p", "lech_cagr", "lech_sharpe_20bps", "lech_bam", "chon_cau_hinh"]].round(3).to_string())


def lock_step():
    f = hs.OUT / "KHOA.json"
    if f.exists():
        raise SystemExit("đã khóa")
    t = pd.read_csv(hs.OUT / "tim.csv")
    t = t[t["chon_cau_hinh"]]
    ok = t[t["lech_sharpe"] > 0].sort_values("t", ascending=False).head(3)
    names = sorted(t["name"].unique(), key=lambda n: KINDS.index(n[:-1]))
    lock = {"can_hoc": names, "k": K, "tran": core.LIMIT,
            "ban_khoa": [{"name": r["name"], "horizon": int(r["horizon"])} for r in ok.to_dict("records")] + [{"name": "trung_binh", "horizon": 3}]}
    f.write_text(json.dumps(lock, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f.read_text(encoding="utf-8"))


def holm(p):
    p = np.asarray(p, float)
    order, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        top = max(top, min(1.0, p[j] * (len(p) - i)))
        out[j] = top
    return out


NEIGHBOURS = {"k=0,35": {"k": 0.35}, "k=1,0": {"k": 1.0}, "trần 5%": {"limit": 0.05}, "trần 15%": {"limit": 0.15},
              "phí 20 bps": {"fee": 2 * m.FEE}, "trễ 5 phiên": {"lag": 5}, "30 mã": {"n": 30}, "100 mã": {"n": 100}}


def test_step():
    mark = hs.OUT / "DA_MO_KIEM.txt"
    if mark.exists():
        raise SystemExit("đoạn KIỂM đã mở: " + mark.read_text(encoding="utf-8"))
    lock = json.loads((hs.OUT / "KHOA.json").read_text(encoding="utf-8"))
    tables, single = {}, {}
    for window, years in (("tim", hs.TIM), ("kiem", hs.KIEM)):
        for n in lock["can_hoc"]:
            s = seed_scores("that", n[:-1], n[-1], years)
            if len(s) < (1 if n.startswith("ridge") else 5):
                raise SystemExit(f"thiếu dự đoán {window} {n}")
            tables[n, window], single[n, window] = average(s.values()), s
        tables["trung_binh", window] = average([tables[n, window] for n in lock["can_hoc"]])
    mark.write_text("đã mở", encoding="utf-8")
    d, c, inside, rf = context()
    (hs.CACHE / "khoa").mkdir(exist_ok=True)
    rows, ics, curves, near = [], [], {}, []
    for q in lock["ban_khoa"]:
        n, k = q["name"], q["horizon"]
        pd.concat([tables[n, w] for w in ("tim", "kiem")]).to_parquet(hs.CACHE / "khoa" / f"{n}_{k}t.parquet", index=False)
        for w in ("tim", "kiem"):
            r, full, big, a, b = evaluate(n, tables[n, w], k, w, d, c, rf, inside)
            each = {s: ic(t, d, k)[full.index] for s, t in single.get((n, w), {}).items()}
            r["ic_seed_lech"] = np.std([v.mean() for v in each.values()], ddof=1) if len(each) > 1 else np.nan
            rows.append(r)
            curves.setdefault(f"{n}_{k}t", []).append(a)
            curves.setdefault("loi50_thang" if k == 1 else "loi50_quy", []).append(b)
            for tag, kw in NEIGHBOURS.items():
                x = compare(c, tables[n, w], k, w, rf, **kw)[0]
                near.append({"name": n, "horizon": k, "window": w, "bien_the": tag, **{v: x[v] for v in ("sharpe", "sharpe_loi", "lech_sharpe", "lech_cagr", "p")}})
            if w == "kiem":
                for s, v in each.items():
                    ics += ic_rows(n, s, w, k, "toàn", v)
                ics += ic_rows(n, "tb", w, k, "toàn", full) + ic_rows(n, "tb", w, k, "50 lớn", big)
    out = pd.DataFrame(rows)
    test = out["window"] == "kiem"
    out.loc[test, "p_holm"] = holm(out.loc[test, "p"])
    out.to_csv(hs.OUT / "kiem.csv", index=False, float_format="%.6f")
    append("ic_theo_thang.csv", ics, ["model", "seed", "window", "date", "ky_thang", "pham_vi"])
    log_trial(out[test].to_dict("records"), "KIỂM, mở một lần.")
    pd.DataFrame(near).to_csv(hs.OUT / "do_ben.csv", index=False, float_format="%.6f")
    lines = {k: pd.concat(v[:2]) for k, v in curves.items()}
    index = pd.DataFrame({k: v[~v.index.duplicated()] for k, v in lines.items()})
    index["sp500"] = m.table("benchmark").set_index("date")["adj_close"].pct_change().reindex(index.index)
    index.rename_axis("date").to_csv(hs.OUT / "curves.csv", float_format="%.6f")
    print(out[["name", "horizon", "window", "thang", "ic", "t", "ic_50", "t_50", "ic_tho", "ic_seed_lech", "sharpe", "sharpe_loi", "lech_sharpe",
               "diff_low", "diff_high", "p", "p_holm", "cagr", "cagr_loi", "max_drawdown", "max_drawdown_loi", "lech_sharpe_20bps", "lech_cagr_20bps", "lech_bam"]].round(3).to_string())
    print(pd.DataFrame(near).pivot_table(index=["name", "horizon", "window"], columns="bien_the", values="lech_sharpe").round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"gia": fake_step, "gia_lap": repeat_step, "suc_manh": power_step, "tim": search_step, "khoa": lock_step, "kiem": test_step}[sys.argv[1]]()
