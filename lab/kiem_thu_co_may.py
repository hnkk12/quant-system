"""L4c: cỗ máy tìm kiếm có hay "tìm ra" thứ không có không. `python -m lab.kiem_thu_co_may [gia] [may] [spa]`

gia: kho chiến lược chọn mã bằng điểm ngẫu nhiên trên giá thật (tương quan thật, tín hiệu bằng 0) rồi chạy nguyên
     quy trình: lấy bản Sharpe cao nhất đoạn TÌM, chấm ở đoạn KIỂM.
spa: White Reality Check, Hansen SPA, PBO, Deflated Sharpe trên các đường lãi đã lưu.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from data.config import ROOT
from evaluation.statistics import deflated_sharpe, pbo
from lab.kiem_thu import OUT, load_panel, schedule, simulate_fast, stats, top_weights

FIRST, SPLIT = pd.Timestamp("2011-01-03"), pd.Timestamp("2018-01-01")
POOL = ROOT / ".cache" / "lab_kiem-thu" / "pool.npz"
KINDS = {"bền": 1.0, "nửa bền": 0.8, "mới mỗi quý": 0.0}  # tự tương quan của điểm giữa hai quý


def random_weights(p, cap, rows, n, rho, equal, count, rng):
    """Tỷ trọng (kỳ, bản, mã): n mã điểm cao nhất, điểm ngẫu nhiên; tỷ trọng là dãy tỷ trọng thật của top n quý đó."""
    N = cap.shape[1]
    out = np.zeros((len(rows), count, N))
    z = rng.standard_normal((count, N))
    for i, r in enumerate(rows):
        if i:
            z = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal((count, N)) if rho < 1 else z
        ok = np.flatnonzero(np.isfinite(cap[r]))
        profile = np.sort(top_weights(cap[r], n, 0.10))[::-1][:n]
        if equal:
            profile = np.full(n, 1 / n)
        pick = ok[np.argsort(-z[:, ok], axis=1)[:, :n]]
        np.put_along_axis(out[i], pick, np.broadcast_to(profile, pick.shape), axis=1)
    return out


def jk_z(r, b):
    """z của chênh Sharpe (Jobson-Korkie sửa bởi Memmel); r: (phiên, bản), b: (phiên,)."""
    T = len(b)
    s1, s2 = r.mean(0) / r.std(0, ddof=1), b.mean() / b.std(ddof=1)
    c = ((r - r.mean(0)) * (b - b.mean())[:, None]).mean(0) / r.std(0) / b.std()
    v = (2 - 2 * c + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * c ** 2)) / T
    return (s1 - s2) / np.sqrt(v)


def judge(r, b, split):
    """Quy trình dự án trên (phiên, K bản): chọn Sharpe cao nhất đoạn TÌM rồi chấm ở KIỂM. Trả dict cờ."""
    a, k = r[:split], r[split:]
    sharpe = a.mean(0) / a.std(0, ddof=1)
    i = int(sharpe.argmax())
    x, y = k[:, i], b[split:]
    zs, zk = jk_z(a[:, [i]], b[:split])[0], jk_z(k[:, [i]], y)[0]
    better = lambda u, v: u.mean() / u.std() > v.mean() / v.std()
    grow = lambda u: np.log1p(u).sum()
    dd = lambda u: (1 - (e := np.cumprod(1 + u)) / np.maximum.accumulate(e)).max()
    win_k = better(x, y) and grow(x) > grow(y)
    return {"chon": i, "hon_o_tim": better(a[:, i], b[:split]) and grow(a[:, i]) > grow(b[:split]), "co_nghia_o_tim": zs > norm.ppf(.95),
            "hon_ca_sharpe_lan_lai_o_kiem": win_k, "qua_them_giam_sau": win_k and dd(x) <= dd(y) + .02,
            "co_nghia_o_kiem": zk > norm.ppf(.95), "qua_het": win_k and dd(x) <= dd(y) + .02 and zk > norm.ppf(.95)}


def fake():
    p = load_panel()
    cap = p.cap
    rows = schedule(p.dates, 3)
    rows = rows[p.dates[rows] >= "2010-12-31"]
    s = p.dates.get_loc(FIRST)
    dates, rf = p.dates[s:], p.rf[s:]
    real = np.array([[top_weights(cap[r], 50, .10)] for r in rows])
    core = simulate_fast(p, rows, real, [10], 1, FIRST)[0][:, 0, 0]
    rng = np.random.default_rng(20261224)
    spx = p.spx[s:]
    pool, table = [], []
    for n in (20, 50):
        for equal in (False, True):
            for kind, rho in KINDS.items():
                count = 2000 if (n == 50 and kind == "bền") else 500
                done = []
                for _ in range(count // 250):
                    W = random_weights(p, cap, rows, n, rho, equal, 250, rng)
                    done.append(simulate_fast(p, rows, W, [10], 1, FIRST)[0][:, :, 0].astype(np.float32))
                nav = np.concatenate(done, 1)
                m = stats(nav, dates, rf)
                for i in range(count):
                    table.append({"so_ma": n, "ty_trong": "đều" if equal else "kiểu vốn hóa", "diem": kind, **{k: float(v[i]) for k, v in m.items()}})
                pool.append((nav[1:] / nav[:-1] - 1)[:, :500])
                print(n, equal, kind, {k: round(float(np.median(v)), 4) for k, v in m.items()}, flush=True)
    table = pd.DataFrame(table)
    table.to_csv(OUT / "null.csv", index=False, float_format="%.6f", encoding="utf-8")
    c = {k: float(v) for k, v in stats(core, dates, rf).items()}
    same = table[(table["so_ma"] == 50) & (table["diem"] == "bền")]
    for w, g in same.groupby("ty_trong"):
        print(w, "lõi 50 đứng phân vị: cagr", (g["cagr"] < c["cagr"]).mean(), "sharpe", (g["sharpe"] < c["sharpe"]).mean(), "giảm sâu",
              (g["max_drawdown"] < c["max_drawdown"]).mean(), "| hơn S&P 500 cagr", (g["cagr"] > stats(spx, dates, rf)["cagr"]).mean())

    pool = np.concatenate(pool, 1) - rf[1:, None].astype(np.float32)  # lãi vượt phi rủi ro
    POOL.parent.mkdir(parents=True, exist_ok=True)
    np.savez(POOL, pool=pool.astype(np.float32), bench=spx[1:] / spx[:-1] - 1 - rf[1:], split=int((dates[1:] < SPLIT).sum()))


def machine():
    """Chạy nguyên quy trình chọn rồi chấm trên kho chiến lược ngẫu nhiên của `gia`."""
    z = np.load(POOL)
    pool, bench, split = z["pool"].astype(np.float64), z["bench"], int(z["split"])
    rng = np.random.default_rng(7)
    out = []
    T = len(bench)
    for K in (1, 8, 24, 100, 352):
        for edge in (None, 0.0, 0.02, 0.04, 0.06):  # None: giá thật, điểm hoán vị; số: ép lãi thật hơn mốc đúng `edge` mỗi năm cho MỘT bản
            flags = []
            for _ in range(2000 if K <= 100 else 1000):
                pick = rng.choice(pool.shape[1], K, replace=False)
                r, b = pool[:, pick], bench
                if edge is not None:
                    active = r - b[:, None]
                    # khối 21 phiên vòng, riêng từng đoạn: thị trường giả cùng tương quan, không lợi thế
                    idx = np.concatenate([lo + (rng.integers(0, m, (int(np.ceil(m / 21)), 1)) + np.arange(21)).ravel()[:m] % m
                                          for lo, m in ((0, split), (split, T - split))])
                    active[:split] -= active[:split].mean(0)  # không lợi thế ở TỪNG đoạn
                    active[split:] -= active[split:].mean(0)
                    active[:, 0] += edge / 252
                    r, b = (b[:, None] + active)[idx], b[idx]
                flags.append(judge(r, b, split))
            f = pd.DataFrame(flags)
            out.append({"so_ban_thu": K, "thi_truong": "điểm hoán vị trên giá thật" if edge is None else "giả, không lợi thế" if edge == 0 else f"giả, 1 bản hơn thật {edge:.0%}/năm",
                        **f.drop(columns="chon").mean().to_dict(), "chon_dung_ban_that": float((f["chon"] == 0).mean()) if edge else np.nan})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
            pd.DataFrame(out).to_csv(OUT / "co_may.csv", index=False, float_format="%.4f", encoding="utf-8")


# ---------- Reality Check, SPA
def stationary(n, block, count, rng):
    """Chỉ số bootstrap dừng (Politis-Romano), độ dài khối trung bình `block`: (count, n)."""
    jump = rng.random((count, n)) < 1 / block
    jump[:, 0] = True
    start = rng.integers(0, n, (count, n))
    pos = np.maximum.accumulate(np.where(jump, np.arange(n), 0), axis=1)
    return (np.take_along_axis(start, pos, 1) + np.arange(n) - pos) % n


def spa(d, block=21, count=4000, seed=0):
    """d: (phiên, bản) lãi vượt mốc. H0: không bản nào có kỳ vọng > 0. Trả p của Reality Check và SPA (l, c, u)."""
    rng = np.random.default_rng(seed)
    n, K = d.shape
    mean = d.mean(0)
    boot = np.empty((count, K))
    for a in range(0, count, 250):
        idx = stationary(n, block, 250, rng)
        boot[a:a + 250] = d[idx].mean(1)
    omega = np.sqrt(n) * boot.std(0, ddof=1)
    rc = np.sqrt(n) * mean.max()
    p_rc = float((np.sqrt(n) * (boot - mean).max(1) >= rc).mean())
    t = max(0.0, (np.sqrt(n) * mean / omega).max())
    limit = -omega / np.sqrt(n) * np.sqrt(2 * np.log(np.log(n)))
    out = {"p_reality_check": p_rc}
    for name, center in (("l", np.maximum(mean, 0)), ("c", np.where(mean >= limit, mean, 0)), ("u", mean)):
        out[f"p_spa_{name}"] = float((np.maximum(0, (np.sqrt(n) * (boot - center) / omega).max(1)) >= t).mean())
    return out


def size_grid():
    """Lãi ngày của 40 cấu hình số mã x trần (cân quý, trễ 1, phí 10 bps) như thể đó là một đợt tìm kiếm."""
    p = load_panel()
    cap, rows = p.cap, schedule(p.dates, 3)
    rows = rows[p.dates[rows] >= "2010-12-31"]
    configs = [(n, c) for n in (10, 20, 30, 50, 75, 100, 200, None) for c in (None, .05, .10, .15, .20)]
    nav, dates = simulate_fast(p, rows, np.array([[top_weights(cap[r], n, c) for n, c in configs] for r in rows]), [10], 1, FIRST)
    r = pd.DataFrame(nav[:, :, 0], dates, [f"{n or 'tất cả'}/{c or 'không trần'}" for n, c in configs]).pct_change().dropna()
    return r.T.drop_duplicates().T, pd.Series(p.spx, p.dates).pct_change()


def groups():
    """{tên nhóm: (bảng lãi ngày, lãi mốc)}."""
    r = ROOT / "report"
    res = ROOT / "data" / "processed" / "results"
    n7 = pd.read_csv(r / "methods_N7_curves.csv", index_col=0, parse_dates=True)
    n3 = pd.read_csv(r / "methods_N3_curves.csv", index_col=0, parse_dates=True)
    out = {"N7 + N3 (04/2011-09/2024)": (pd.concat([n7.drop(columns="sp500").add_prefix("N7_"), n3.drop(columns="sp500").add_prefix("N3_")], axis=1).dropna(), n7["sp500"])}
    level = {}
    for path in sorted(res.glob("stocks_*")):
        e = pd.read_parquet(path / "equity.parquet").set_index("date")["equity"]
        level[path.name] = e
    level = pd.DataFrame(level).pct_change().dropna()
    bench = pd.read_parquet(ROOT / "data/processed/stocks_v2/benchmark.parquet").set_index("date")["close"]
    bench = bench[bench.index < "2024-12-24"].pct_change()
    out["Công thức gốc 2015-2024"] = (level[[c for c in level if "benchmark" not in c]], bench)
    f0 = pd.read_csv(res / "f0_equity_stocks.csv", index_col=0, parse_dates=True).pct_change().dropna()
    out["F0/ML cổ phiếu 2020-2024"] = (f0.drop(columns="sp500"), f0["sp500"])
    both = pd.concat([f0.drop(columns="sp500"), out["N7 + N3 (04/2011-09/2024)"][0]], axis=1).dropna()
    out["Gộp mọi bản cổ phiếu 2020-09/2024"] = (both, f0["sp500"])
    crypto = pd.read_csv(res / "f0_equity_crypto.csv", index_col=0, parse_dates=True).pct_change().dropna()
    out["Crypto so BTC 2018-2024"] = (crypto.drop(columns="btc"), crypto["btc"])
    mixed = pd.read_csv(res / "f0_equity_mixed.csv", index_col=0, parse_dates=True).pct_change().dropna()
    out["Danh mục trộn so S&P 500 2020-2024"] = (mixed.drop(columns="sp500"), mixed["sp500"])
    out["Lưới số mã x trần 2011-2024"] = size_grid()
    for name, col, files in (("Q2 đa tài sản 2015-2019", "bench", ("B", "C", "E", "G4", "G5")), ("Q2 sự kiện 2016-2019", "vu_tru", ("I1", "I2"))):
        x, b = {}, None
        for key in files:
            for f in sorted(r.glob(f"quant_Q2_{key}-*.csv")):
                e = pd.read_csv(f, index_col=0, parse_dates=True)
                x[f.stem[9:]] = e["base"].pct_change() - e[col].pct_change()  # mỗi họ có mốc riêng
        x = pd.DataFrame(x).dropna()
        out[name] = (x, pd.Series(0.0, x.index))
    return out


def spa_all():
    rows = []
    ledger = pd.read_csv(ROOT / "experiments.csv").drop_duplicates(["stage", "market", "name", "config"])
    count = len(ledger)
    for name, (r, b) in groups().items():
        b = b.reindex(r.index)
        own = (b == 0).all()
        d = (r.sub(b, axis=0)).to_numpy()
        row = {"nhom": name, "so_ban": r.shape[1], "tu": r.index[0], "den": r.index[-1], "tot_nhat": r.columns[d.mean(0).argmax()],
               "hon_moi_nam": d.mean(0).max() * 252, **spa(d)}
        if not own:  # cùng mức dao động với mốc: hỏi về Sharpe thay vì lãi
            scaled = (r / r.std() * b.std()).sub(b, axis=0).to_numpy()
            row |= {"tot_nhat_cung_dao_dong": r.columns[scaled.mean(0).argmax()], "p_spa_c_cung_dao_dong": spa(scaled)["p_spa_c"]}
        row["pbo_hon_moc"] = pbo(r.sub(b, axis=0))["pbo"]
        active = d.mean(0) / d.std(0, ddof=1) * 252 ** .5
        best = int(active.argmax())
        row |= {"ir_tot_nhat": active[best], "dsr_phan_hon_moc": deflated_sharpe(d[:, best], active, 252, count)["dsr"], "so_ban_tru_hao": count,
                # như trên nhưng độ rộng của các lần thử lấy theo nhiễu thuần (1/căn số năm), không bị các bản rất tệ kéo rộng ra
                "dsr_nhieu_thuan": deflated_sharpe(d[:, best], np.resize([-1.0, 1.0], count) * (252 / len(d)) ** .5, 252, count)["dsr"]}
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else str(v)) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "spa.csv", index=False, float_format="%.5f", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for job in sys.argv[1:] or ["gia", "may", "spa"]:
        {"gia": fake, "may": machine, "spa": spa_all}[job]()
