"""L3b: kiểm độ khớp của phân phối lãi lỗ 1/3/12 tháng (21/63/252 phiên).

    python -m lab.bien_dong_l3b tim     thị trường Mỹ (French) 1931-2004: mỗi cách khóa một bản
    python -m lab.bien_dong_l3b kiem    lõi 50 từ 2011 và French 2005-2024 cho bản đã khóa

Chốt trước khi chạy:
- Ngày dự báo cách nhau 21 phiên. Kỳ 3 và 12 tháng: kiểm định trên kỳ không chồng nhau (lấy cách 3 và 12 ngày dự báo, bắt đầu từ ngày đầu);
  báo thêm khoảng kết quả qua mọi điểm bắt đầu.
- Tham số GJR ước lượng lại mỗi năm (French) hoặc mỗi quý (lõi 50), bằng dữ liệu tới ngày dự báo.
- Lõi 50: tỷ trọng của quý gần nhất áp lên lịch sử giá từ 2005 để dự báo; thực tế là đường lãi lõi 50 cân mỗi quý, sau phí 10 bps.
- Lãi kỳ vọng dùng khi kiểm định: trung bình lãi ngày của thị trường Mỹ từ 7/1926 tới ngày dự báo (biết được lúc đó). Báo thêm 6%, 8%, 10%.
- Khóa mỗi cách (chuẩn, FHS, khối) một bản: CRPS trung bình ba kỳ, chia cho CRPS của `block_all`, thấp nhất trên TÌM.
- ĐẠT ở một kỳ: trong từng mẫu (lõi 50 2011-2024; French 2005-2024; French 1931-2024), 9 phép thử (Kupiec 50/80/95%, Christoffersen độc lập
  50/80/95%, PIT KS, PIT Berkowitz, Kupiec đuôi trái 5%) không phép nào bị bác ở mức 5% sau hiệu chỉnh Holm; cả ba mẫu đều phải đạt.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import xlogy
from scipy.stats import chi2, kstest, norm
from statsmodels.stats.multitest import multipletests

from evaluation import methods as M
from lab import bien_dong as B
from lab.bien_dong_l3a import OUT, TMP, core_targets, held

STEP, HS = 21, tuple(B.HORIZONS.values())
KIND = {"normal_har": "chuẩn", "normal_gjr": "chuẩn", "fhs_gjr": "FHS", "fhs_direct": "FHS", "block_all": "khối", "block_10y": "khối"}
GRID = np.arange(0.025, 0.98, 0.025)
MEANS = {"lich_su": None, "6%": 0.06, "8%": 0.08, "10%": 0.10}


def market():
    f = M.french("F-F_Research_Data_Factors_daily_CSV.zip", "french_v2")
    return (f["mkt_rf"] + f["rf"]).dropna()


def job(tag, history, days, actual, usual, names, seed):
    """Một khối ngày dùng chung tham số GJR (ước lượng tại ngày đầu khối). actual: đường lãi thực tế; usual: lãi kỳ vọng lịch sử theo ngày."""
    rows, params = [], None
    grown = np.concatenate([[1.0], np.cumprod(1 + actual.to_numpy())])
    for day in days:
        r = history[history.index <= day]
        if params is None and any(n.endswith("gjr") for n in names):
            params = B.gjr_params(r)
        k = actual.index.searchsorted(day, side="right")  # phiên đầu tiên sau ngày dự báo
        for name in names:
            rng = np.random.default_rng([seed, int(day.strftime("%Y%m%d"))])
            for h, sample in B.METHODS[name](r, HS, rng, params=params).items():
                real = grown[k + h] / grown[k] - 1 if k + h < len(grown) else np.nan
                for label, mean in MEANS.items():
                    x = np.sort(B.shift(sample, usual[day] if mean is None else mean, h))
                    q = np.quantile(x, GRID)
                    error = real - q
                    rows.append({"mau": tag, "date": day, "cach": name, "ky": h, "lai_gia_dinh": label, "thuc_te": real,
                                 "pit": np.searchsorted(x, real) / len(x) if np.isfinite(real) else np.nan,
                                 "crps": 2 * np.mean(np.maximum(GRID * error, (GRID - 1) * error)),
                                 **{f"q{int(a * 100):02d}": v for a, v in zip(B.LEVELS, np.quantile(x, B.LEVELS))},
                                 **{f"lo{int(a * 100)}": float((x < -a).mean()) for a in B.LOSSES}})
    return rows


def expected(m):
    """Lãi kỳ vọng mỗi năm theo trung bình lãi ngày từ 1926 tới từng ngày."""
    return (1 + m.expanding(252).mean()) ** 252 - 1


def french_jobs(names, start, end):
    m = market()
    days = m.index[(m.index >= "1931-01-01")][::STEP]
    days = days[(days >= start) & (days < end)]
    use = expected(m)
    return [("french", m, d, m, use, names, 0) for _, d in pd.Series(days, days).groupby(days.year)]


def core_jobs(names):
    p, members = M.prices(("date", "symbol", "adj_close")), M.Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    weights = core_targets(p, members, wide)
    actual = M.simulate(weights, wide)
    use = expected(market())
    use = use.reindex(use.index.union(wide.index)).ffill()
    first = wide.index.get_loc(min(weights)) + 1  # đường lãi bắt đầu từ phiên thứ hai sau tín hiệu đầu tiên
    days, quarters = wide.index[first::STEP], pd.DatetimeIndex(sorted(weights))
    group = quarters[quarters.searchsorted(days, side="right") - 1]
    return [("loi50", held(wide, weights[q]), d, actual, use, names, 1) for q, d in pd.Series(days, days).groupby(group)]


# ---------- kiểm định
def kupiec(hit, p):
    n, x = len(hit), int(hit.sum())
    f = x / n
    return chi2.sf(2 * (xlogy(x, f) + xlogy(n - x, 1 - f) - xlogy(x, p) - xlogy(n - x, 1 - p)), 1)


def christoffersen(hit):
    """Độc lập: lần này trượt có làm lần sau dễ trượt hơn không."""
    a, b = hit[:-1].astype(int), hit[1:].astype(int)
    c = np.array([[np.sum((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)], dtype=float)
    total, row = c.sum(0) / c.sum(), c / np.maximum(c.sum(1, keepdims=True), 1)
    return chi2.sf(max(2 * (xlogy(c, row).sum() - xlogy(c, total[None, :]).sum()), 0), 1)


def berkowitz(u):
    """PIT đổi sang chuẩn rồi thử trung bình 0, phương sai 1, không tự tương quan (3 bậc tự do)."""
    z = norm.ppf(np.clip(u, 5e-4, 1 - 5e-4))
    x, y = np.column_stack([np.ones(len(z) - 1), z[:-1]]), z[1:]
    e = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return chi2.sf(max(2 * (norm.logpdf(e, scale=e.std()).sum() - norm.logpdf(y).sum()), 0), 3)


def tests(u):
    out = {}
    for level in (50, 80, 95):
        tail = (1 - level / 100) / 2
        miss = (u < tail) | (u > 1 - tail)
        out |= {f"bao_phu_{level}": 1 - miss.mean(), f"kupiec_{level}": kupiec(miss, 2 * tail), f"christ_{level}": christoffersen(miss)}
    return out | {"duoi_5": (u < 0.05).mean(), "kupiec_duoi5": kupiec(u < 0.05, 0.05), "pit_ks": kstest(u, "uniform").pvalue,
                  "pit_berkowitz": berkowitz(u), "pit_tb": u.mean(), "pit_lech": u.std()}


PVALUES = [*[f"{a}_{b}" for a in ("kupiec", "christ") for b in (50, 80, 95)], "kupiec_duoi5", "pit_ks", "pit_berkowitz"]


def judge(d):
    """Bảng kiểm định theo (mẫu, cách, kỳ, lãi giả định), trên kỳ không chồng nhau."""
    rows = []
    for (tag, name, h, label), g in d.groupby(["mau", "cach", "ky", "lai_gia_dinh"]):
        g = g.sort_values("date").dropna(subset=["pit"])
        k = h // STEP
        each = [tests(g["pit"].to_numpy()[i::k]) for i in range(k)]
        ok = [not multipletests([t[c] for c in PVALUES], method="holm")[0].any() for t in each]
        z = g.iloc[::k]
        row = {"mau": tag, "cach": name, "loai": KIND[name], "ky": h, "lai_gia_dinh": label, "so_ky": len(z), **each[0], "dat_holm": ok[0],
               "ti_le_diem_dau_dat": np.mean(ok), "bao_phu_80_min": min(t["bao_phu_80"] for t in each), "bao_phu_80_max": max(t["bao_phu_80"] for t in each),
               "crps": g["crps"].mean()}
        for a in (0, 10, 20, 30):
            hit = (z["thuc_te"] < -a / 100).to_numpy()
            p = z[f"lo{a}"].to_numpy()
            row |= {f"lo{a}_du_bao": p.mean(), f"lo{a}_thuc": hit.mean(), f"lo{a}_thuc_moi_diem": (g["thuc_te"] < -a / 100).mean(),
                    f"lo{a}_z": (hit - p).sum() / np.sqrt((p * (1 - p)).sum()) if p.sum() > 0 else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def run(phase):
    start = time.time()
    path = OUT / "khoa_l3b.json"
    if phase == "tim":
        jobs = french_jobs(list(KIND), "1931", "2005")
    else:
        names = list(json.loads(path.read_text(encoding="utf-8"))["khoa"].values())
        jobs = core_jobs(names) + french_jobs(names, "2005", "2025")
    done = Parallel(n_jobs=3, batch_size=1)(delayed(job)(*j) for j in jobs)
    d = pd.DataFrame([x for r in done for x in r])
    d.to_parquet(TMP / f"l3b_{phase}.parquet", index=False)
    if phase == "tim":
        # chỉ dùng kỳ đích kết thúc trước 2005; file gốc giữ đủ để ghép dải 1931-2024 ở bước kiểm
        m = market().index
        last = {h: m[m.searchsorted(pd.Timestamp("2005-01-01")) - 1 - h] for h in HS}
        d.loc[d["date"] > d["ky"].map(last), ["pit", "crps", "thuc_te"]] = np.nan
        c = d[d["lai_gia_dinh"] == "lich_su"].groupby(["ky", "cach"])["crps"].mean().unstack()
        ratio = c.div(c["block_all"], axis=0).mean()
        lock = {kind: ratio[[n for n in KIND if KIND[n] == kind]].idxmin() for kind in dict.fromkeys(KIND.values())}
        path.write_text(json.dumps({"khoa": lock, "ti_so_crps": ratio.round(5).to_dict()},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        print(c.round(5).to_string(), "\n", ratio.round(4).to_dict(), "\n", lock)
        judge(d).to_csv(OUT / "bao_phu_tim.csv", index=False, float_format="%.5f")
    else:
        old = pd.read_parquet(TMP / "l3b_tim.parquet")
        recent = d[d["mau"] == "french"]
        whole = pd.concat([old[old["cach"].isin(set(recent["cach"]))], recent], ignore_index=True)
        t = pd.concat([d[d["mau"] == "loi50"], recent.assign(mau="french_2005"), whole.assign(mau="french_1931")], ignore_index=True)
        t.to_parquet(TMP / "l3b_all.parquet", index=False)
        table = judge(t)
        table.to_csv(OUT / "bao_phu.csv", index=False, float_format="%.5f")
        t[t["lai_gia_dinh"] == "lich_su"].drop(columns="lai_gia_dinh").to_csv(OUT / "pit.csv", index=False, float_format="%.5f")
        main = table[table["lai_gia_dinh"] == "lich_su"]
        print(main.pivot(index=["cach", "ky"], columns="mau", values="dat_holm"))
        print(main[["mau", "cach", "ky", "so_ky", "bao_phu_50", "bao_phu_80", "bao_phu_95", "duoi_5", "pit_ks", "pit_berkowitz", "dat_holm"]].round(3).to_string())
    print(f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run(sys.argv[1])
