"""Đợt 2 của kiem-thu: tính lại độc lập L1 (thư viện French) và L3 (bao phủ, QLIKE).

    python -m lab.kiem_thu_dot2 l1 | l3b | l3a

KHÔNG import lab/lich_su*.py, lab/bien_dong*.py hay evaluation/*; chỉ đọc CSV của họ để so. Mọi chuỗi lãi dừng trước 24/12/2024.
"""
import hashlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from data.config import ROOT
from lab.kiem_thu import OUT

RAW, V2 = ROOT / "data" / "raw" / "lab_lich-su", ROOT / "data" / "raw" / "french_v2"
LAB = ROOT / "report" / "lab"
rows = []


def note(muc, bao_cao, tinh_lai, sai_so):
    """Một dòng đối chiếu; khớp khi |lệch| <= sai_so."""
    lech = tinh_lai - bao_cao
    rows.append({"muc": muc, "so_bao_cao": bao_cao, "so_tinh_lai": round(float(tinh_lai), 6), "lech": round(float(lech), 6),
                 "khop": "có" if abs(lech) <= sai_so else "KHÔNG"})


def save(part):
    """Ghi vào doi_chieu_L1_L3.csv, thay các dòng của phần này."""
    path = OUT / "doi_chieu_L1_L3.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["muc"].str.startswith(part)], new])
    new.sort_values("muc", kind="stable").to_csv(path, index=False)
    mine = pd.DataFrame(rows)
    print(mine.to_string(), "\nkhớp", (mine.khop == "có").sum(), "trên", len(mine))


def french(path, title=None, digits=6):
    """Khối đầu tiên có tiêu đề chứa `title`: dòng bắt đầu bằng đúng `digits` chữ số."""
    with zipfile.ZipFile(path) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    i = 0 if title is None else next(k for k, s in enumerate(lines) if title.lower() in s.lower())
    while not lines[i].strip().startswith(","):
        i += 1
    head, data = [c.strip() for c in lines[i].split(",")[1:]], {}
    for line in lines[i + 1:]:
        if not re.match(rf"\s*\d{{{digits}}}\s*,", line):
            break
        key, *v = line.split(",")
        data[key.strip()] = [float(a) for a in v]
    t = pd.DataFrame(data, index=head).T
    t.index = pd.to_datetime(t.index, format="%Y%m" if digits == 6 else "%Y%m%d")
    t = t.mask(t <= -99) / 100
    return t[t.index < ("2024-12-01" if digits == 6 else "2024-12-24")]


def cagr(r):
    return float(np.exp(np.log1p(r).sum() * 12 / len(r)) - 1)


def sharpe(x):
    return float(np.mean(x) / np.std(x, ddof=1) * 12 ** 0.5)


def depth(r):
    c = np.r_[1, np.cumprod(1 + np.asarray(r))]
    return float(max(1 - c / np.maximum.accumulate(c)))


def draws(n, size, block, rng, count):
    """Chỉ số bootstrap khối vòng tròn: [bản, n]."""
    k = -(-size // block)
    return ((rng.integers(0, n, (count, k, 1)) + np.arange(block)) % n).reshape(count, -1)[:, :size]


def l1():
    a, b = RAW / "Portfolios_Formed_on_ME_CSV.zip", V2 / "Portfolios_Formed_on_ME_CSV.zip"
    same = french(a, "Value Weight Returns -- Monthly").equals(french(b, "Value Weight Returns -- Monthly")) if b.exists() else None
    print("hai bản ME giống nhau:", same, hashlib.md5(a.read_bytes()).hexdigest()[:8])
    f = french(RAW / "F-F_Research_Data_Factors_CSV.zip")
    m, rf = f["Mkt-RF"] + f["RF"], f["RF"]
    big = french(a, "Value Weight Returns -- Monthly")["Hi 10"]
    print("cửa sổ", big.index[0], big.index[-1], len(big), "thiếu", big.isna().sum(), "cùng lịch", big.index.equals(m.index))
    ref = pd.read_csv(LAB / "lich-su" / "L1a_vung.csv").iloc[0]
    for k, mine in {"cagr": cagr(big), "mkt_cagr": cagr(m), "sharpe": sharpe(big - rf), "mkt_sharpe": sharpe(m - rf),
                    "max_drawdown": depth(big), "mkt_max_drawdown": depth(m)}.items():
        note(f"L1a {k}", ref[k], mine, 5e-6)
    old = pd.read_csv(LAB / "lich-su" / "L1a_thap_ky.csv").query("region=='US' and group=='top10'").set_index("decade")
    for d in range(1920, 2030, 10):
        i = (big.index.year >= d) & (big.index.year < d + 10)
        note(f"L1a thập kỷ {d}s nhóm lớn", old.at[f"{d}s", "cagr"], cagr(big[i]), 5e-6)
        note(f"L1a thập kỷ {d}s thị trường", old.at[f"{d}s", "mkt_cagr"], cagr(m[i]), 5e-6)
    lose = pd.read_csv(LAB / "lich-su" / "L1a_xac_suat_thua.csv").query("region=='US' and group=='top10'").set_index("years")
    wa, wb, rng = (1 + big).cumprod().to_numpy(), (1 + m).cumprod().to_numpy(), np.random.default_rng(7)
    wa, wb, gap = np.r_[1, wa], np.r_[1, wb], (np.log1p(big) - np.log1p(m)).to_numpy()
    for y in (1, 3, 5, 10):
        h = 12 * y
        less = wa[h:] / wa[:-h] < wb[h:] / wb[:-h]
        note(f"L1a thua {y} năm, trượt", lose.at[y, "p_thua_truot"], less.mean(), 1e-5)
        note(f"L1a thua {y} năm, rời nhau", lose.at[y, "p_thua_roi"], less[::h].mean(), 1e-5)
        ends = [less[k::h].mean() for k in range(h)]
        boot = gap[draws(len(gap), h, min(24, h), rng, 20000)].sum(1)
        note(f"L1a thua {y} năm, bootstrap", lose.at[y, "p_thua_bootstrap"], (boot < 0).mean(), 0.025)
        print(f"{y} năm: rời nhau theo điểm bắt đầu {min(ends):.0%}-{max(ends):.0%}, số kỳ {len(less[::h])}")
    # theo nửa: tỷ lệ thua 10 năm có do một đoạn không
    ends10 = big.index[119:]
    w10 = wa[120:] / wa[:-120] < wb[120:] / wb[:-120]
    print("thua 10 năm theo thập kỷ kết thúc:", pd.Series(w10, ends10).groupby(ends10.year // 10 * 10).mean().round(2).to_dict())

    kiem = pd.read_csv(LAB / "lich-su" / "L1b_kiem.csv")
    US = {"BE": ("6_Portfolios_2x3", "BIG HiBM"), "OP": ("6_Portfolios_ME_OP_2x3", "BIG HiOP"), "INV": ("6_Portfolios_ME_INV_2x3", "BIG LoINV"),
          "MOM": ("6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR")}
    AWAY = {"BE": ("6_Portfolios_ME_BE-ME", "BIG HiBM"), "OP": ("6_Portfolios_ME_OP", "BIG HiOP"), "INV": ("6_Portfolios_ME_INV", "BIG LoINV"),
            "MOM": ("6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR")}
    spin, found, more = {"BE": 1, "OP": 1, "INV": 1, "MOM": 3}, {}, []
    for region in ("US", "Developed_ex_US", "Europe", "Japan", "Asia_Pacific_ex_Japan"):
        us = region == "US"
        g = f if us else french(RAW / f"{region}_3_Factors_CSV.zip")
        t = pd.DataFrame({k: french(RAW / f"{'' if us else region + '_'}{name}_CSV.zip", "Weighted Returns -- Monthly")[c]
                          for k, (name, c) in (US if us else AWAY).items()})
        t["mkt"], t["rf"] = g["Mkt-RF"] + g["RF"], g["RF"]
        t = t["2005-01-01" if us else "1990-11-01":]
        if t.isna().any().any():
            raise ValueError(region)
        for variant, names in (("ca_bon", ["MOM", "OP", "BE", "INV"]), ("gia_tri", ["BE"])):
            for mult in (1, 2):
                fee, value, nav = mult * (10 if us else 20) / 1e4, None, [1.0]
                for x in t[names].to_numpy():
                    total = nav[-1]
                    want = np.full(len(names), total / len(names))
                    paid = fee * np.abs(want - (value if value is not None else 0)).sum()
                    value = want * (1 - paid / total)
                    value = value * (1 + x - np.array([spin[n] for n in names]) * 2 * fee / 12)
                    nav.append(value.sum())
                r = pd.Series(np.diff(nav) / nav[:-1], t.index)
                a, b = (r - t.rf).to_numpy(), (t.mkt - t.rf).to_numpy()
                gap = sharpe(a) - sharpe(b)
                i = draws(len(a), len(a), 12, np.random.default_rng(11), 10000)
                s = lambda z: z[i].mean(1) / z[i].std(1, ddof=1) * 12 ** 0.5
                p = float((s(a) - s(b) <= 0).mean())
                found[(variant, region, mult)] = (cagr(r), sharpe(a), cagr(t.mkt), gap, p)
                if variant == "ca_bon" and mult == 1:
                    for lo, hi in (("1990", "2004"), ("2005", "2024")):
                        z = t.loc[lo:hi]
                        if len(z):
                            q = r.loc[lo:hi]
                            more.append({"vung": region, "doan": f"{lo}-{hi}", "ca_bon": cagr(q), "thi_truong": cagr(z.mkt),
                                         "chenh_sharpe": sharpe(q - z.rf) - sharpe(z.mkt - z.rf)})
    for mult in (1, 2):
        keys = [k for k in found if k[2] == mult]
        order, worst, adj = sorted(keys, key=lambda k: found[k][4]), 0, {}
        for j, k in enumerate(order):
            worst = max(worst, min(1, found[k][4] * (len(keys) - j)))
            adj[k] = worst
        for k in keys:
            if k[0] != "ca_bon" and mult == 2:
                continue
            o = kiem[(kiem.variant == k[0]) & (kiem.region == k[1]) & (kiem.fee_mult == mult)].iloc[0]
            tag = f"L1b {k[0]} {k[1]} phí x{mult}"
            for label, col, val, tol in (("CAGR", "cagr", found[k][0], 2e-5), ("Sharpe", "sharpe", found[k][1], 2e-4), ("CAGR thị trường", "mkt_cagr", found[k][2], 5e-6),
                                         ("chênh Sharpe", "d_sharpe", found[k][3], 2e-4), ("p", "p_1phia", found[k][4], 0.02), ("p Holm", "p_holm", adj[k], 0.1)):
                note(f"{tag} {label}", o[col], val, tol)
    pd.DataFrame(more).round(4).to_csv(OUT / "l1b_theo_doan.csv", index=False)
    print(pd.DataFrame(more).round(3).to_string())
    save("L1")


# ---------- L3b
H, STEP, SIMS = 252, 21, 10000


def cloud(log_returns, rng, block=21, horizon=H, years=10, sims=SIMS):
    """Mẫu lãi gộp (nhân) của `horizon` phiên từ khối `block` phiên trong `years` năm cuối, trung bình đúng bằng 1."""
    x = np.asarray(log_returns)[-252 * years:] if years else np.asarray(log_returns)
    k = -(-horizon // block)
    i = (rng.integers(0, len(x) - block + 1, (sims, k, 1)) + np.arange(block)).reshape(sims, -1)[:, :horizon]
    g = np.exp(x[i].sum(1))
    return g / g.mean()


def kupiec(miss, p):
    n, x = len(miss), int(np.sum(miss))
    like = lambda q: (x * np.log(q) if x else 0) + ((n - x) * np.log(1 - q) if n > x else 0)
    return float(chi2.sf(2 * (like(x / n) - like(p)), 1))


def passes(u):
    """9 phép thử của L3b, tự viết lại; True nếu không phép nào bị bác sau Holm 5%."""
    from scipy.stats import kstest
    p = [kupiec(u < 0.05, 0.05), kstest(u, "uniform").pvalue]
    for level in (0.5, 0.8, 0.95):
        miss = np.abs(u - 0.5) > level / 2
        p.append(kupiec(miss, 1 - level))
        a, b, ll = miss[:-1], miss[1:], 0.0
        for state in (False, True):
            for nxt in (False, True):
                c = np.sum((a == state) & (b == nxt))
                if c:
                    ll += c * np.log(c / np.sum(a == state)) - c * np.log(np.mean(b == nxt))
        p.append(float(chi2.sf(max(2 * ll, 0), 1)))
    z = norm.ppf(np.clip(u, 5e-4, 1 - 5e-4))
    rho, mu = np.polyfit(z[:-1], z[1:], 1)
    e = z[1:] - mu - rho * z[:-1]
    p.append(float(chi2.sf(2 * (norm.logpdf(e, scale=e.std()).sum() - norm.logpdf(z[1:]).sum()), 3)))
    return all(q > 0.05 / (len(p) - i) for i, q in enumerate(sorted(p)))


def grid(tag, history, level, days, usual):
    """history(day) -> log lãi biết tới ngày đó; level: Series NAV thực tế. Một dòng mỗi ngày dự báo."""
    out, nav, idx = [], level.to_numpy(), level.index
    for day in days:
        k, x = idx.get_loc(day), history(day)
        base = cloud(x, np.random.default_rng([5, day.toordinal()]))
        real = nav[k + H] / nav[k] - 1 if k + H < len(nav) else np.nan
        last10 = np.exp(np.cumsum(x[-2520:]))
        row = {"mau": tag, "date": day, "thuc_te": real, "sut_10_nam": float(max(1 - last10 / np.maximum.accumulate(last10)))}
        for name, m in (("lich_su", usual[day]), ("6%", 0.06), ("8%", 0.08), ("10%", 0.10)):
            s = base * (1 + m) - 1
            row |= {f"pit {name}": float((s < real).mean()) if np.isfinite(real) else np.nan} | {f"lo{c} {name}": float((s < -c / 100).mean()) for c in (0, 10, 20, 30)}
        out.append(row)
    return pd.DataFrame(out)


def l3b():
    f = french(V2 / "F-F_Research_Data_Factors_daily_CSV.zip", digits=8)
    m = f["Mkt-RF"] + f["RF"]
    lm = np.log1p(m)
    usual = (1 + m.expanding(252).mean()) ** 252 - 1
    level = (1 + m).cumprod()
    days = m.index[m.index >= "1931-01-01"][::STEP]
    fr = grid("french", lambda d: lm[:d].to_numpy(), level, days, usual)
    from lab.kiem_thu import load_panel, schedule, simulate_slow, top_weights
    p = load_panel("2005-01-01")
    cap, targets = p.cap, {}
    for i in schedule(p.dates, 3):
        if p.dates[i] >= pd.Timestamp("2011-03-31"):
            w = top_weights(cap[i], 50, 0.10)
            targets[p.dates[i]] = pd.Series(w[w > 0], p.symbols[w > 0])
    nav = simulate_slow(p, targets, 10, 1)
    raw = pd.DataFrame(p.adj, p.dates, p.symbols).pct_change(fill_method=None).where(np.isfinite(p.close))
    keys, memo = pd.DatetimeIndex(sorted(targets)), {}

    def past(day):
        q = keys[keys <= day][-1]
        if q not in memo:
            memo.clear()
            w = targets[q]
            x = raw[w.index]
            have = (x.notna() * w).sum(axis=1)
            memo[q] = np.log1p(((x * w).sum(axis=1) / have)[have > 0.5])
        return memo[q][:day].to_numpy()

    around = usual.reindex(usual.index.union(p.dates)).ffill()
    co = grid("loi50", past, nav, nav.index[::STEP], around)
    every = pd.concat([co, fr], ignore_index=True)
    every.to_csv(OUT / "l3b_pit.csv", index=False, float_format="%.5f")
    ref = pd.read_csv(LAB / "bien-dong" / "bao_phu.csv").query("cach=='block_10y' and ky==252").set_index(["mau", "lai_gia_dinh"])
    summary = []
    for tag, g in (("loi50", co), ("french_2005", fr[fr.date >= "2005-01-01"]), ("french_1931", fr)):
        g = g.dropna(subset=["thuc_te"])
        for mean in ("lich_su", "6%", "8%", "10%"):
            z, o = g.iloc[::12], ref.loc[(tag, mean)]
            u = z[f"pit {mean}"].to_numpy()
            ok = [passes(g[f"pit {mean}"].to_numpy()[k::12]) for k in range(12)]
            name = f"L3b {tag} lãi {mean}"
            row = {"mau": tag, "lai": mean, "so_ky": len(z), "dat": ok[0], "ti_le_diem_dau_dat": np.mean(ok)}
            one = 1.01 / len(z)  # một kỳ rơi sát biên là đổi 1/số kỳ
            for c in (50, 80, 95):
                miss = np.abs(u - 0.5) > c / 200
                row |= {f"phu{c}": 1 - miss.mean(), f"kupiec{c}": kupiec(miss, 1 - c / 100)}
                note(f"{name} bao phủ {c}", o[f"bao_phu_{c}"], row[f"phu{c}"], one)
                if mean == "lich_su":
                    note(f"{name} Kupiec {c} p", o[f"kupiec_{c}"], row[f"kupiec{c}"], 0.25)
            for c in (10, 20, 30):
                fact = (z.thuc_te < -c / 100).mean()
                row |= {f"lo{c}": z[f"lo{c} {mean}"].mean(), f"lo{c}_thuc": fact, f"lo{c}_thuc_moi_diem": (g.thuc_te < -c / 100).mean()}
                if mean in ("lich_su", "8%"):
                    note(f"{name} lỗ>{c}% dự báo", o[f"lo{c}_du_bao"], row[f"lo{c}"], 0.005)
                    note(f"{name} lỗ>{c}% thực tế", o[f"lo{c}_thuc"], fact, 1e-4)
            note(f"{name} đạt Holm", float(o["dat_holm"]), float(ok[0]), 0)
            note(f"{name} tỷ lệ điểm bắt đầu đạt", o["ti_le_diem_dau_dat"], row["ti_le_diem_dau_dat"], 0.09)
            summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "l3b_bao_phu.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string())
    # 10 năm gần nhất êm hay dữ có làm lệch đuôi không
    g = fr.dropna(subset=["thuc_te"]).copy()
    g["nhom"] = np.where(g.sut_10_nam < 0.4, "10 năm trước không có đợt sập 40%", "có đợt sập 40%")
    t = g.groupby("nhom").agg(so_diem=("thuc_te", "size"), tu=("date", "min"), lo10=("lo10 8%", "mean"), lo10_thuc=("thuc_te", lambda x: (x < -.1).mean()),
                              lo20=("lo20 8%", "mean"), lo20_thuc=("thuc_te", lambda x: (x < -.2).mean()), lo30=("lo30 8%", "mean"),
                              lo30_thuc=("thuc_te", lambda x: (x < -.3).mean()), xau_nhat=("thuc_te", "min"))
    t.to_csv(OUT / "l3b_theo_10_nam_truoc.csv", float_format="%.4f")
    print(t.round(3).to_string())
    print("sụt sâu nhất 10 năm trước, hiện tại (French tới 12/2024):", fr.sut_10_nam.iloc[-1])
    save("L3b")


# ---------- L3a
def ols_ahead(x, y, h=22, least=750):
    """Hồi quy mở rộng: dự báo dòng i chỉ học từ dòng j <= i - h. Trả (dự báo, phương sai phần dư)."""
    x = np.column_stack([np.ones(len(x)), x])
    good, k = np.isfinite(x).all(1), x.shape[1]
    out, noise = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for i in range(h, len(y)):
        use = np.flatnonzero(good[:i - h + 1] & np.isfinite(y[:i - h + 1]))
        if good[i] and len(use) >= least:
            b, *_ = np.linalg.lstsq(x[use], y[use], rcond=None)
            e = y[use] - x[use] @ b
            out[i], noise[i] = x[i] @ b, e @ e / (len(use) - k)
    return out, noise


def l3a():
    p = pd.read_parquet(ROOT / "data/processed/multi/prices.parquet", filters=[("symbol", "==", "SPY"), ("date", ">=", pd.Timestamp("1993-01-29")),
                                                                             ("date", "<", pd.Timestamp("2024-12-24"))]).set_index("date").sort_index()
    r = p.adj_close.pct_change()
    gk = (0.5 * np.log(p.high / p.low) ** 2 - (2 * np.log(2) - 1) * np.log(p.close / p.open) ** 2).clip(lower=0)
    r, gk = r.iloc[1:], gk.iloc[1:]
    v = r ** 2
    goal = v[::-1].rolling(22).mean()[::-1].shift(-1)  # trung bình 22 phiên SAU ngày dự báo
    har, _ = ols_ahead(np.column_stack([v * 1e4, v.rolling(5).mean() * 1e4, v.rolling(22).mean() * 1e4]), (goal * 1e4).to_numpy())
    low = 0.01 * v.rolling(252).mean() + 1e-9
    down = v.where(r < 0, 0.0)
    x = np.column_stack([*[np.log(gk.rolling(n).mean() + low) for n in (1, 5, 22)], *[np.log(v.rolling(n).mean() + low) for n in (22, 66)],
                         *[down.rolling(n).mean() / (v.rolling(n).mean() + low) for n in (5, 22)],
                         r.rolling(22).sum().clip(upper=0) / np.sqrt(22 * (v.rolling(22).mean() + low))])
    lev, noise = ols_ahead(x, np.log(goal.clip(lower=1e-6)).to_numpy())
    seen = goal.shift(22)
    a, b = seen.cummin().clip(lower=1e-6), seen.cummax()
    pred = pd.DataFrame({"har": har / 1e4, "de_cu": np.exp(lev + noise / 2)}, r.index)
    pred = pred.clip(lower=a, upper=b, axis=0).assign(actual=goal).dropna()
    ratio = pred[["har", "de_cu"]].rdiv(pred.actual, axis=0)
    loss = ratio - np.log(ratio) - 1
    ref = pd.read_csv(LAB / "bien-dong" / "qlike_kiem.csv").query("nhom=='spy'").set_index("mo_hinh")
    k = loss.loc["2018-01-01":]
    print(len(k), k.index[0], k.index[-1], (~pred.index.isin(loss.index)).sum())
    note("L3a KIỂM số ngày", ref.at["har", "so_ngay"], len(k), 0)
    note("L3a KIỂM QLIKE HAR", ref.at["har", "qlike"], k.har.mean(), 0.003)
    note("L3a KIỂM QLIKE bản đề cử", ref.at["lev_log_g", "qlike"], k.de_cu.mean(), 0.003)
    d = (k.de_cu - k.har).to_numpy()
    e, n = d - d.mean(), len(d)
    s = e @ e / n + 2 * sum((1 - j / 45) * (e[j:] @ e[:-j]) / n for j in range(1, 45))
    note("L3a KIỂM p Diebold-Mariano", ref.at["lev_log_g", "dm_p"], 2 * norm.sf(abs(d.mean() / np.sqrt(s / n))), 0.01)
    end = pd.Series(r.index, r.index).shift(-22).reindex(loss.index)
    t = loss[(loss.index >= "2008-01-01") & (end < pd.Timestamp("2018-01-01"))]
    tim = pd.read_csv(LAB / "bien-dong" / "qlike_tim.csv").query("nhom=='spy' and mau=='chung tu 2008'").set_index("mo_hinh")
    note("L3a TÌM QLIKE HAR", tim.at["har", "qlike"], t.har.mean(), 0.003)
    note("L3a TÌM QLIKE bản đề cử", tim.at["lev_log_g", "qlike"], t.de_cu.mean(), 0.003)
    feb = k.loc["2020-02"].mean()
    note("L3a QLIKE 02/2020 HAR", 15.5, feb.har, 0.1)
    note("L3a QLIKE 02/2020 bản đề cử", 30.0, feb.de_cu, 0.1)
    print("trung vị", k.median().round(3).to_dict(), "bỏ 1-3/2020:", k[(k.index < "2020-01-01") | (k.index >= "2020-04-01")].mean().round(3).to_dict())
    print("theo năm\n", k.groupby(k.index.year).mean().round(3).to_string())
    k.groupby(k.index.year).mean().rename_axis("nam").to_csv(OUT / "l3a_qlike_theo_nam.csv", float_format="%.4f")
    save("L3a")


# ---------- danh mục hôm nay
def outlook_today():
    """Phân phối 12 tháng của danh mục trên trang, tính riêng từ giá gốc. Chỉ đo rủi ro: lãi đã trừ trung bình, không báo lãi thật."""
    from report import decision
    d = decision.compute()
    w, last = d["weights"], d["last"]
    p = pd.read_parquet(ROOT / "data/processed/stocks/prices.parquet", columns=["date", "symbol", "adj_close"], filters=[("symbol", "in", list(w.index))])
    r = p[p.date <= last].pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    have = (r.notna() * w).sum(axis=1)
    x = np.log1p(((r * w).sum(axis=1) / have)[have > 0.5]).to_numpy()
    f = french(V2 / "F-F_Research_Data_Factors_daily_CSV.zip", digits=8)
    beta = d["market"]["beta"]
    long = np.log1p((beta * f["Mkt-RF"] + f["RF"]).clip(lower=-0.99)).to_numpy()
    print("số phiên", len(x), "vốn không có giá bình quân 10 năm", round(float(1 - have.iloc[-2520:].mean()), 3), "beta", round(beta, 3))

    def line(name, sample, mean, k=1.0):
        z = np.exp(np.log(sample) * k)
        z = z / z.mean() * (1 + mean) - 1
        return {"cach": name, "lai_gia_dinh": mean, **{f"q{int(q * 100):02d}": np.quantile(z, q) for q in (.05, .25, .5, .75, .95)},
                **{f"lo{c}": (z < -c / 100).mean() for c in (0, 10, 20, 30, 40, 50)}}

    rng = lambda: np.random.default_rng(3)
    out, n = [], 100000
    for m in (0.04, 0.06, 0.08, 0.10):
        out.append(line("như trang: khối 21 phiên, 10 năm", cloud(x, rng(), sims=n), m))
    for b in (63, 126):
        out.append(line(f"khối {b} phiên, 10 năm", cloud(x, rng(), b, sims=n), 0.08))
    out.append(line("khối 21 phiên, từ đầu dữ liệu", cloud(x, rng(), years=None, sims=n), 0.08))
    for name, part in (("1926", long), ("2005", long[f.index >= "2005"]), ("1997", long[f.index >= "1997"])):
        out.append(line(f"thị trường Mỹ x beta, từ {name}, khối 21", cloud(part, rng(), years=None, sims=n), 0.08))
    out.append(line("thị trường Mỹ x beta, từ 1926, khối 126", cloud(long, rng(), 126, years=None, sims=n), 0.08))
    # bỏ từng năm trong 10 năm: con số nhạy tới đâu
    y = x[-2520:]
    drop = [line("", cloud(np.delete(y, slice(k * 252, (k + 1) * 252)), rng()), 0.08) for k in range(10)]
    t = pd.DataFrame(out)
    t.to_csv(OUT / "outlook_hom_nay.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string())
    print("bỏ từng năm:", {c: (round(min(z[c] for z in drop), 3), round(max(z[c] for z in drop), 3)) for c in ("q05", "q95", "lo0", "lo10", "lo20", "lo30")})
    # giảm sâu nhất trong 12 tháng (người giữ nhìn thấy trên đường đi), không chỉ điểm cuối
    for name, z in (("10 năm", y), ("1926", long)):
        i = (rng().integers(0, len(z) - 20, (20000, 12, 1)) + np.arange(21)).reshape(20000, -1)
        path = np.cumsum(z[i] - z.mean() + np.log(1.08) / 252, axis=1)
        c = np.exp(np.c_[np.zeros(len(path)), path])
        dd = (1 - c / np.maximum.accumulate(c, 1)).max(1)
        print("giảm từ đỉnh trong 12 tháng,", name, {f">{q}%": round(float((dd > q / 100).mean()), 3) for q in (10, 20, 30, 40, 50)}, "giữa", round(float(np.median(dd)), 3))
    for c in ("q05", "q25", "q50", "q75", "q95", "lo0", "lo10", "lo20", "lo30"):
        note(f"outlook hôm nay {c}", float(d["ahead"][c]), t.loc[2, c], 0.012)
    save("outlook")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
