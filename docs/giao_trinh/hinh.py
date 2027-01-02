"""Vẽ mọi hình của giáo trình ra SVG trong docs/giao_trinh/hinh/. Hình có chữ "minh họa" dùng số dựng để giảng, còn lại đọc từ dữ liệu dự án.

Hiệu suất chiến lược chỉ dùng dữ liệu trước 24/12/2024.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).parent / "hinh"
B, O, G, P, K, L = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#888888", "#e3e6ea"
INK = "#1f2933"
V2, LAB = ROOT / "data/processed/stocks_v2", ROOT / "report/lab"
CUT = "2024-12-23"
plt.rcParams.update({"font.family": "Segoe UI", "svg.fonttype": "none", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b8bfc7", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.grid": True, "grid.color": L, "grid.linewidth": .7, "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
                     "figure.constrained_layout.use": True, "xtick.major.size": 0, "ytick.major.size": 0})
FIGS = {}


def fig(f):
    FIGS[f.__name__] = f
    return f


def vn(x, d=0):
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")


pct = lambda d=0: FuncFormatter(lambda x, _: vn(x * 100, d) + "%")
num = lambda d=0: FuncFormatter(lambda x, _: vn(x, d))
new = lambda w=5.2, h=2.7, **k: plt.subplots(figsize=(w, h), **k)


def save(name, f):
    for ax in f.axes:
        for a in (ax.xaxis, ax.yaxis):
            if isinstance(a.get_major_locator(), matplotlib.ticker.AutoLocator):
                a.set_major_locator(matplotlib.ticker.MaxNLocator("auto", steps=[1, 2, 5, 10]))
    f.savefig(OUT / f"{name}.svg", transparent=True)
    plt.close(f)


def boxes(ax, items, w, h, colors=None, size=8.5):
    """items: [(x, y, chữ)] tâm ô."""
    for i, (x, y, t) in enumerate(items):
        c = (colors or [B])[i % len(colors or [B])]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=c + "1a", ec=c, lw=1.1))
        ax.text(x, y, t, ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax, a, b, color=K, style="-|>", rad=0, lw=1.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, color=color, lw=lw, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def blank(w, h, xl, yl):
    f, ax = new(w, h)
    ax.set_xlim(*xl), ax.set_ylim(*yl), ax.axis("off")
    return f, ax


def bench():
    return pd.read_parquet(V2 / "benchmark.parquet").set_index("date")["adj_close"].sort_index()[:CUT]


def curves():
    return pd.read_csv(ROOT / "report/methods_N7_curves.csv", index_col=0, parse_dates=True)[["c", "sp500"]]


def stock(symbols, column="adj_close", start="2005-01-01", end=CUT):
    p = pd.read_parquet(V2 / "prices.parquet", filters=[("symbol", "in", symbols), ("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(end))])
    return p.pivot(index="date", columns="symbol", values=column)


# ---------- Phần I
@fig
def quy_trinh():
    f, ax = blank(5.2, 3.0, (0, 10), (0, 6))
    top = [(1.3, 4.9, "Dữ liệu\nmiễn phí"), (3.75, 4.9, "Cổng chất\nlượng"), (6.2, 4.9, "Tín hiệu,\nmô hình"), (8.65, 4.9, "Danh mục")]
    low = [(8.65, 2.9, "Backtest\ncó phí"), (6.2, 2.9, "Kiểm định\nthống kê"), (3.75, 2.9, "Đạt hay\ntrượt"), (1.3, 2.9, "Trang web")]
    boxes(ax, top, 1.95, 1.15, [B]); boxes(ax, low, 1.95, 1.15, [O, O, O, G])
    for a, b in zip(top, top[1:]): arrow(ax, (a[0] + .99, a[1]), (b[0] - .99, b[1]))
    arrow(ax, (8.65, 4.3), (8.65, 3.5))
    for a, b in zip(low, low[1:]): arrow(ax, (a[0] - .99, a[1]), (b[0] + .99, b[1]))
    boxes(ax, [(4.97, .8, "Danh mục giả lập chạy tới tương lai, ghi vào sổ không sửa lùi được")], 9.3, .85, [P])
    arrow(ax, (3.75, 2.3), (3.75, 1.25)); arrow(ax, (1.3, 1.25), (1.3, 2.3))
    save("quy_trinh", f)


@fig
def tang_truong():
    c = (1 + curves()).cumprod() * 10000
    f, ax = new()
    ax.plot(c["c"], color=B, label="50 công ty lớn"); ax.plot(c["sp500"], color=K, label="S&P 500")
    ax.set_yscale("log"); ax.set_yticks([10000, 20000, 40000, 60000]); ax.yaxis.set_major_formatter(num()); ax.minorticks_off(); ax.set_ylabel("USD, thang log"); ax.legend(loc="upper left")
    save("tang_truong", f)


@fig
def so_lenh():
    f, ax = new(5.2, 2.5)
    p = np.array([99.97, 99.98, 99.99, 100.01, 100.02, 100.03]); q = [900, 600, 300, 250, 500, 800]
    ax.barh(range(6), q, color=[G] * 3 + [O] * 3, height=.7)
    ax.set_yticks(range(6), [vn(x, 2) for x in p]); ax.grid(axis="y", visible=False); ax.set_xlabel("Số cổ phiếu chờ khớp"); ax.set_ylabel("Giá, USD")
    ax.text(330, 2, "giá mua tốt nhất (bid)", va="center"); ax.text(280, 3, "giá bán tốt nhất (ask)", va="center")
    ax.axhline(2.5, color=INK, lw=.9, ls="--"); ax.set_xlim(0, 1000)
    save("so_lenh", f)


@fig
def chia_tach():
    p = stock(["NVDA"], "close", "2024-01-02", "2024-09-30")["NVDA"]
    raw = p * np.where(p.index < "2024-06-10", 10, 1)
    f, ax = new()
    ax.plot(p.index, raw, color=O, label="Giá người mua thấy lúc đó"); ax.plot(p, color=B, label="Giá đã điều chỉnh")
    ax.axvline(pd.Timestamp("2024-06-10"), color=K, lw=1, ls="--"); ax.text(pd.Timestamp("2024-06-14"), 760, "tách 10 thành 1\n10/06/2024".replace("10 thành 1", "1 thành 10"), va="top")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%Y")); ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2)); ax.set_ylabel("USD"); ax.yaxis.set_major_formatter(num()); ax.legend(loc="upper left")
    save("chia_tach", f)


@fig
def lai_kep():
    f, ax = new()
    y = np.arange(31)
    for r, c in ((.05, K), (.10, B), (.15, O)):
        v = 10000 * (1 + r) ** y; ax.plot(y, v, color=c); ax.text(30.3, v[-1], f"{vn(r*100)}%: {vn(v[-1])}", va="center", fontsize=8.5)
    ax.set_xlim(0, 38); ax.set_xticks(range(0, 31, 5)); ax.set_xlabel("Năm"); ax.set_ylabel("USD"); ax.yaxis.set_major_formatter(num())
    save("lai_kep", f)


@fig
def giam_sau():
    e = (1 + curves()).cumprod(); d = e / e.cummax() - 1
    f, ax = new(5.2, 2.4)
    ax.fill_between(d.index, d["sp500"], 0, color=K, alpha=.25, lw=0, label="S&P 500"); ax.plot(d["c"], color=B, lw=1.1, label="50 công ty lớn")
    ax.yaxis.set_major_formatter(pct()); ax.set_ylabel("So với đỉnh gần nhất"); ax.legend(loc="lower left", ncols=2)
    save("giam_sau", f)


@fig
def duoi_day():
    r = bench().pct_change().dropna(); z = (r - r.mean()) / r.std()
    f, a = new(5.2, 2.6, ncols=2)
    x = np.linspace(-6, 6, 300)
    a[0].hist(z, bins=np.arange(-6, 6.1, .25), density=True, color=B, alpha=.55); a[0].plot(x, stats.norm.pdf(x), color=O); a[0].set_title("Toàn cảnh", fontsize=9)
    k = np.array([2, 3, 4, 5, 6]); real = [(z.abs() > j).sum() for j in k]; want = [2 * stats.norm.sf(j) * len(z) for j in k]
    a[1].plot(k, real, "o-", color=B, label="Thực tế"); a[1].plot(k, np.maximum(want, 1e-3), "o-", color=O, label="Phân phối chuẩn"); a[1].set_yscale("log"); a[1].set_ylim(1e-3, 2000)
    a[1].set_yticks([.001, .1, 10, 1000], ["0,001", "0,1", "10", "1.000"]); a[1].set_title("Số ngày vượt k độ lệch chuẩn", fontsize=9); a[1].set_xlabel("k"); a[1].legend(fontsize=8); a[0].set_xlabel("Lãi ngày, đơn vị độ lệch chuẩn"); a[0].yaxis.set_major_formatter(num(1))
    save("duoi_day", f); print("duoi_day", len(z), dict(zip(k, real)), [round(w, 4) for w in want])


@fig
def ba_tuong_quan():
    rng = np.random.default_rng(1)
    f, a = new(5.2, 1.95, ncols=3, sharey=True)
    for ax, rho in zip(a, (0, .5, .9)):
        x = rng.standard_normal((250, 2)); y = rho * x[:, 0] + np.sqrt(1 - rho ** 2) * x[:, 1]
        ax.scatter(x[:, 0], y, s=5, color=B, alpha=.55, lw=0); ax.set_title(f"ρ = {vn(rho, 1)}", fontsize=9); ax.set_xticks([-2, 0, 2]); ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
    save("ba_tuong_quan", f)


@fig
def hoi_quy():
    s = stock(["AAPL"], start="2019-12-01")["AAPL"].resample("ME").last().pct_change().dropna(); m = bench().resample("ME").last().pct_change().reindex(s.index)
    s, m = s[:"2024-11"], m[:"2024-11"]
    q = stats.linregress(m, s)
    f, ax = new(4.4, 2.9)
    ax.scatter(m, s, s=14, color=B, alpha=.7, lw=0); x = np.array([-.13, .14]); ax.plot(x, q.intercept + q.slope * x, color=O)
    ax.xaxis.set_major_formatter(pct()); ax.yaxis.set_major_formatter(pct()); ax.set_xlabel("Lãi tháng của S&P 500"); ax.set_ylabel("Lãi tháng của AAPL")
    ax.text(-.125, .17, f"beta = {vn(q.slope, 2)}\nR² = {vn(q.rvalue**2, 2)}"); save("hoi_quy", f)
    print("hoi_quy", len(s), q.slope, q.intercept, q.rvalue ** 2, q.stderr, q.pvalue, q.intercept / q.intercept_stderr)


@fig
def sai_so_sharpe():
    y = np.arange(1, 41)
    f, ax = new(5.2, 2.5)
    ax.fill_between(y, .5 - 1.96 / np.sqrt(y), .5 + 1.96 / np.sqrt(y), color=B, alpha=.18, lw=0, label="Khoảng 95%"); ax.axhline(.5, color=B, label="Sharpe thật 0,5"); ax.axhline(0, color=INK, lw=.9)
    ax.set_xlabel("Số năm dữ liệu"); ax.set_ylabel("Sharpe đo được"); ax.yaxis.set_major_formatter(num(1)); ax.legend(); ax.set_xlim(1, 40)
    save("sai_so_sharpe", f)


# ---------- Phần II
@fig
def da_dang():
    p = pd.read_parquet(V2 / "prices.parquet", columns=["date", "symbol", "adj_close"], filters=[("date", ">=", pd.Timestamp("2018-12-31")), ("date", "<=", pd.Timestamp(CUT))])
    r = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None).iloc[1:]
    m = pd.read_parquet(V2 / "membership.parquet"); live = m[(m["start_date"] <= "2019-01-01") & (m["end_date"].isna() | (m["end_date"] > CUT))]["symbol"]
    r = r[[c for c in r if c in set(live)]].dropna(axis=1); rng = np.random.default_rng(0); n = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200]
    v = r.to_numpy(); out = [np.mean([v[:, rng.choice(v.shape[1], k, False)].mean(1).std() for _ in range(300)]) * 252 ** .5 for k in n]; floor = v.mean(1).std() * 252 ** .5
    f, ax = new(5.2, 2.6)
    ax.plot(n, out, "o-", color=B, ms=4); ax.axhline(floor, color=O, ls="--", lw=1.2); ax.text(200, floor - .006, "phần không thể xóa: rủi ro thị trường", va="top", ha="right"); ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"]); ax.minorticks_off()
    ax.set_ylim(.15, None); ax.yaxis.set_major_formatter(pct()); ax.set_xlabel("Số cổ phiếu, chọn ngẫu nhiên, chia đều"); ax.set_ylabel("Dao động năm"); save("da_dang", f)
    print("da_dang", v.shape, dict(zip(n, np.round(out, 3))), floor)


@fig
def bien_hieu_qua():
    w = np.linspace(0, 1, 101); m1, m2, s1, s2 = .06, .12, .12, .22
    f, ax = new(5.2, 2.8)
    for rho, c in ((1, K), (.3, B), (-.5, G)):
        s = np.sqrt((w * s1) ** 2 + ((1 - w) * s2) ** 2 + 2 * w * (1 - w) * rho * s1 * s2); ax.plot(s, w * m1 + (1 - w) * m2, color=c, label=f"ρ = {vn(rho, 1)}")
    ax.plot([s1, s2], [m1, m2], "o", color=INK, ms=5); ax.text(s1 + .004, m1 - .003, "A", va="top"); ax.text(s2 + .004, m2, "B"); ax.set_xlim(.06, .25)
    ax.xaxis.set_major_formatter(pct()); ax.yaxis.set_major_formatter(pct()); ax.set_xlabel("Rủi ro (độ lệch chuẩn năm)"); ax.set_ylabel("Lãi kỳ vọng năm"); ax.legend(loc="upper left"); save("bien_hieu_qua", f)


@fig
def tuong_quan_ma():
    s = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "JPM", "BAC", "XOM", "CVX", "JNJ", "PG", "KO", "WMT"]
    c = stock(s, start="2019-12-31").pct_change().corr().loc[s, s]
    f, ax = new(4.7, 3.7); im = ax.imshow(c, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f5f7", B]), vmin=0, vmax=1)
    ax.set_xticks(range(len(s)), s, rotation=90, fontsize=7.5); ax.set_yticks(range(len(s)), s, fontsize=7.5); ax.grid(False)
    for i in range(len(s)):
        for j in range(len(s)):
            if i != j: ax.text(j, i, vn(c.iloc[i, j], 1), ha="center", va="center", fontsize=6.5, color="white" if c.iloc[i, j] > .6 else INK)
    f.colorbar(im, ax=ax, shrink=.8, format=num(1)); save("tuong_quan_ma", f)


@fig
def nhan_to_ff():
    t = french()
    f, ax = new(5.2, 2.7)
    for k, n, c in (("SMB", "Nhỏ trừ lớn (SMB)", O), ("HML", "Rẻ trừ đắt (HML)", G), ("UMD", "Thắng trừ thua (đà giá)", P)):
        ax.plot((1 + t[k]).cumprod(), color=c, label=n)
    ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]); ax.minorticks_off(); ax.set_ylabel("Giá trị của 1 USD, thang log"); ax.legend(loc="upper left", fontsize=8); save("nhan_to_ff", f)
    print("ff", t.index[0], t.index[-1], {k: (round(t[k].mean() * 12, 4), round(t[k].mean() / t[k].std() * len(t) ** .5, 2), round(t[k]["2005":].mean() * 12, 4)) for k in t})


def french():
    """Nhân tố ngày của Kenneth French, cộng dồn thành tháng."""
    import re, zipfile
    out = {}
    for path in ("french_v2/F-F_Research_Data_Factors_daily_CSV.zip", "french/F-F_Momentum_Factor_daily_CSV.zip"):
        z = zipfile.ZipFile(ROOT / "data/raw" / path)
        rows = [[x.strip() for x in r.split(",")] for r in z.read(z.namelist()[0]).decode("latin1").splitlines()]
        head = next(r for r in rows if len(r) > 1 and r[0] == "")
        t = pd.DataFrame([r[:len(head)] for r in rows if re.fullmatch(r"\d{8}", r[0])]).set_index(0).astype(float) / 100
        t.index = pd.to_datetime(t.index)
        for k, n in enumerate(head[1:], 1):
            out["UMD" if n.lower().startswith("mom") else n] = t[k][t[k] > -.99]
    d = pd.DataFrame(out).dropna()
    return ((1 + d).resample("ME").prod() - 1)[:"2024-11"]


@fig
def ty_trong_50():
    t = pd.read_csv(ROOT / "data/processed/decision/log.csv"); t = t[t["date"] == t["date"].max()].sort_values("weight", ascending=False)
    top = t.head(15); rest = t["weight"].iloc[15:].sum(); y = np.arange(16)[::-1]; v = [*top["weight"], rest]
    f, ax = new(5.2, 3.5); ax.barh(y, v, color=[O] + [B] * 14 + [K], height=.7); ax.axvline(.1, color=O, lw=1, ls="--"); ax.text(.102, 7, "trần 10%")
    ax.set_yticks(y, [*top["symbol"], "35 mã còn lại"]); [ax.text(a + .002, b, vn(a * 100, 1) + "%", va="center", fontsize=8, bbox={"fc": "white", "ec": "none", "pad": .8}) for a, b in zip(v, y)]
    ax.xaxis.set_major_formatter(pct()); ax.set_xlabel("Tỷ trọng"); ax.grid(axis="y", visible=False); save("ty_trong_50", f); print("50", t["date"].iloc[0], t["weight"].head(5).sum(), t["weight"].head(10).sum(), t["weight"].tail(25).sum(), 1 / (t["weight"] ** 2).sum())


@fig
def thap_ky():
    t = pd.read_csv(LAB / "lich-su/L1a_thap_ky.csv"); t = t[(t["region"] == "US") & (t["group"] == "top10")]
    f, ax = new(5.2, 2.4); ax.bar(t["decade"].str.replace("s", ""), t["d_cagr"], color=[B if v > 0 else O for v in t["d_cagr"]], width=.65); ax.axhline(0, color=INK, lw=.9)
    ax.yaxis.set_major_formatter(pct(0)); ax.set_ylabel("Hơn thị trường mỗi năm"); ax.set_xlabel("Thập niên bắt đầu từ"); ax.grid(axis="x", visible=False); save("thap_ky", f)


# ---------- Phần III
@fig
def dung_thoi_diem():
    f, ax = blank(5.2, 1.75, (0, 10), (0, 3.4)); ax.plot([.3, 9.7], [1.5, 1.5], color=INK, lw=1.2)
    for x, t, d, c in ((1.3, "Hết quý", "30/09", K), (4.6, "Nộp hồ sơ cho SEC", "05/11", B), (5.9, "Được phép dùng", "từ 06/11", G), (8.6, "Cân danh mục", "31/12", P)):
        ax.plot(x, 1.5, "o", color=c, ms=7); up = x != 5.9; ax.text(x, 1.95 if up else 1.05, f"{t}\n{d}", ha="center", va="bottom" if up else "top")
    ax.annotate("", (4.45, 1.18), (1.45, 1.18), arrowprops={"arrowstyle": "<->", "color": O}); ax.text(2.95, 1.02, "chưa ai biết số này", ha="center", va="top", color="#b8450f"); save("dung_thoi_diem", f)


@fig
def thieu_ma():
    t = pd.read_csv(LAB / "kiem-thu/thieu_ma.csv"); f, ax = new(5.2, 2.2); ax.bar(t["nam"], t["thieu_pct"], color=B, width=.65); ax.set_xticks(t["nam"][::2]); ax.yaxis.set_major_formatter(pct()); ax.set_ylabel("Thành viên thiếu giá"); ax.grid(axis="x", visible=False); save("thieu_ma", f)


@fig
def nhip_giao_dich():
    f, ax = blank(5.2, 1.7, (0, 10), (0, 3.3))
    boxes(ax, [(1.7, 1.9, "Đóng cửa ngày t\ntính tín hiệu"), (5, 1.9, "Đóng cửa ngày t+1\nkhớp lệnh, trả phí"), (8.3, 1.9, "Từ ngày t+2\nbắt đầu tính lãi")], 2.75, 1.25, [B, O, G]); arrow(ax, (3.1, 1.9), (3.6, 1.9)); arrow(ax, (6.4, 1.9), (6.9, 1.9))
    ax.text(5, .55, "Lãi của ngày t và t+1 không được tính vào thành tích", ha="center", color="#b8450f"); save("nhip_giao_dich", f)


@fig
def phi_an_lai():
    t = pd.concat([pd.read_csv(LAB / "m/tim.csv"), pd.read_csv(LAB / "m/kiem.csv")]); x = np.arange(len(t)); f, ax = new(5.2, 2.6)
    for k, (c, n, col) in enumerate((("ls_sharpe_gross", "Trước phí", B), ("ls_sharpe", "Sau phí", O), ("ls_sharpe_2x", "Phí gấp đôi", K))): ax.bar(x + (k - 1) * .26, t[c], .24, color=col, label=n)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(x, [*t["method"][:-1], "C5"]); ax.text(2, .5, "2013-2017", ha="center"); ax.text(5, .5, "2018-2024", ha="center"); ax.axvline(4.5, color=K, lw=.9, ls="--"); ax.set_ylim(-1.2, .75); ax.yaxis.set_major_formatter(num(1)); ax.set_ylabel("Sharpe"); ax.legend(ncols=3, loc="lower center", fontsize=8, bbox_to_anchor=(.5, 1)); ax.grid(axis="x", visible=False); save("phi_an_lai", f)


@fig
def loi_tach():
    a = pd.read_csv(LAB / "m/lan_1/duong_lai.csv", index_col=0, parse_dates=True)["ls"]; b = pd.read_csv(LAB / "m/duong_lai.csv", index_col=0, parse_dates=True)["ls"]
    f, ax = new(5.2, 2.5); ax.plot((1 + a).cumprod() * 10000, color=O, label="Lượt 1: còn lỗi nhìn trước"); ax.plot((1 + b).cumprod() * 10000, color=B, label="Lượt 2: đã sửa"); ax.axvline(pd.Timestamp("2018-01-01"), color=K, lw=1, ls="--"); ax.text(pd.Timestamp("2018-02-15"), 8650, "bắt đầu đoạn kiểm"); ax.yaxis.set_major_formatter(num()); ax.set_ylabel("USD"); ax.legend(loc="upper left"); save("loi_tach", f)


@fig
def ba_doan():
    f, ax = blank(5.2, 1.45, (2010, 2028), (0, 2.6))
    for a, b, t, c in ((2011, 2018, "TÌM\nđược thử thoải mái", B), (2018, 2024.97, "KIỂM\nmở một lần", O), (2024.97, 2026.97, "Để riêng\n24 tháng", P)):
        ax.add_patch(FancyBboxPatch((a + .04, 1), b - a - .08, 1.1, boxstyle="square,pad=0", fc=c + "22", ec=c)); ax.text((a + b) / 2, 1.55, t, ha="center", va="center", fontsize=8 if b - a > 3 else 7.2)
    for x, t in ((2011, "2011"), (2018, "2018"), (2024.97, "24/12/2024"), (2026.97, "12/2026")): ax.text(x, .85, t, ha="right" if x == 2024.97 else "center", va="top")
    save("ba_doan", f)


@fig
def thu_nhieu():
    n = np.unique(np.logspace(0, 3, 40).astype(int)); rng = np.random.default_rng(0); f, ax = new(5.2, 2.5)
    for y, c in ((5, O), (10, B), (20, G)):
        ax.plot(n, [rng.standard_normal((3000, k)).max(1).mean() / np.sqrt(y) for k in n], color=c, label=f"{y} năm dữ liệu")
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 465, 1000], ["1", "10", "100", "465", "1.000"]); ax.minorticks_off(); ax.yaxis.set_major_formatter(num(1)); ax.set_xlabel("Số bản đã thử, tất cả đều vô dụng"); ax.set_ylabel("Sharpe của bản đẹp nhất"); ax.legend(); save("thu_nhieu", f)
    print("thu_nhieu", {(k, y): round(rng.standard_normal((20000, k)).max(1).mean() / y ** .5, 2) for k in (20, 100, 465) for y in (5, 10, 14)})


@fig
def bootstrap():
    x = curves().to_numpy(); n = len(x); rng = np.random.default_rng(0); s = rng.integers(0, n, (4000, n // 21 + 1)); d = []
    for row in s:
        i = ((row[:, None] + np.arange(21)) % n).ravel()[:n]; y = x[i]; q = y.mean(0) / y.std(0) * 252 ** .5; d.append(q[0] - q[1])
    lo, hi = np.quantile(d, [.025, .975]); f, ax = new(5.2, 2.4); ax.hist(d, 60, color=B, alpha=.6); ax.axvline(0, color=INK, lw=1.2); [ax.axvline(v, color=O, ls="--", lw=1.2) for v in (lo, hi)]
    ax.xaxis.set_major_formatter(num(2)); ax.set_xlabel("Chênh Sharpe giữa 50 công ty lớn và S&P 500 trong mỗi lần lấy mẫu lại"); ax.set_ylabel("Số lần"); ax.text(lo, ax.get_ylim()[1], f" {vn(lo, 2)}", va="top"); ax.text(hi, ax.get_ylim()[1], f" {vn(hi, 2)}", va="top"); save("bootstrap", f); print("bootstrap", lo, hi, np.mean(np.array(d) <= 0))


@fig
def suc_manh():
    t = pd.read_csv(LAB / "kiem-thu/power.csv"); f, ax = new(5.2, 2.5)
    for (a, g), c in zip([x for x in t.groupby("loi_the_nam") if round(x[0], 4) in (.01, .02, .03)], (K, B, O)): ax.plot(g["so_nam"], g["suc_manh_ly_thuyet"], color=c, label=f"Hơn thật {vn(a*100)}% một năm")
    ax.axhline(.8, color=INK, lw=.9, ls="--"); ax.set_xlim(0, 50); ax.yaxis.set_major_formatter(pct()); ax.set_xlabel("Số năm dữ liệu"); ax.set_ylabel("Cơ hội chứng minh được"); ax.legend(loc="lower right", fontsize=8); save("suc_manh", f)


@fig
def ngau_nhien_50():
    t = pd.read_csv(LAB / "kiem-thu/null.csv"); t = t[(t["so_ma"] == 50) & (t["ty_trong"] == "kiểu vốn hóa")]; f, ax = new(5.2, 2.4); ax.hist(t["cagr"], 50, color=B, alpha=.6); ax.axvline(.154, color=O, lw=1.6); ax.text(.1545, ax.get_ylim()[1] * .95, "50 công ty lớn", va="top"); ax.xaxis.set_major_formatter(pct()); ax.set_xlabel("Lãi mỗi năm, 2011-2024"); ax.set_ylabel("Số danh mục ngẫu nhiên"); save("ngau_nhien_50", f); print("null", len(t), t["cagr"].quantile([.05, .5, .95]).tolist())


# ---------- Phần IV
@fig
def ic_trong_nhu_the_nao():
    rng = np.random.default_rng(3); f, a = new(5.2, 2.0, ncols=3, sharey=True)
    for ax, q in zip(a, (.01, .05, .5)):
        x = rng.standard_normal((500, 2)); y = q * x[:, 0] + np.sqrt(1 - q * q) * x[:, 1]; ax.scatter(x[:, 0], y, s=4, color=B, alpha=.5, lw=0); ax.plot([-3, 3], [-3 * q, 3 * q], color=O); ax.set_title(f"IC = {vn(q, 2)}", fontsize=9); ax.set_xticks([-2, 0, 2]); ax.set_xlabel("Điểm")
    a[0].set_ylabel("Lãi sau đó"); save("ic_trong_nhu_the_nao", f)


NAMES = {"worldquant": "WorldQuant 101", "risk": "Rủi ro thấp", "momentum": "Đà và đảo chiều", "path": "Đường giá", "growth": "Tăng trưởng", "quality": "Chất lượng", "volume_price": "Khối lượng và giá", "event": "Sự kiện, nội bộ", "intraday": "Trong ngày, qua đêm", "value": "Định giá", "liquidity": "Thanh khoản", "issuance": "Phát hành, đầu tư", "seasonal": "Mùa vụ"}


@fig
def ho_tin_hieu():
    t = pd.read_csv(LAB / "m/tin_hieu.csv").groupby("family")[["tìm", "kiểm"]].mean().sort_values("kiểm"); y = np.arange(len(t)); f, ax = new(5.2, 3.3); ax.hlines(y, t["tìm"], t["kiểm"], color="#c3cad2", lw=2); ax.plot(t["tìm"], y, "o", color=O, label="Tìm, 2013-2017"); ax.plot(t["kiểm"], y, "o", color=B, label="Kiểm, 2018-2024"); ax.axvline(0, color=INK, lw=.9); ax.set_yticks(y, [NAMES[i] for i in t.index]); ax.xaxis.set_major_formatter(num(1)); ax.set_xlabel("Sharpe trung bình trước phí của mỗi tín hiệu trong họ"); ax.legend(loc="lower center", ncols=2, fontsize=8, bbox_to_anchor=(.5, 1)); save("ho_tin_hieu", f)


@fig
def khop_qua():
    rng = np.random.default_rng(4); x = np.sort(rng.uniform(-1, 1, 24)); fn = lambda z: np.sin(2.5 * z); y = fn(x) + .35 * rng.standard_normal(24); xt = rng.uniform(-1, 1, 2000); yt = fn(xt) + .35 * rng.standard_normal(2000)
    f, a = new(5.2, 2.5, ncols=2); g = np.linspace(-1, 1, 300); a[0].scatter(x, y, s=12, color=INK, zorder=3)
    for d, c in ((1, K), (3, B), (14, O)): a[0].plot(g, np.polynomial.Polynomial.fit(x, y, d)(g), color=c, label=f"bậc {d}")
    a[0].set_ylim(-2.2, 2.2); a[0].legend(fontsize=7.5, loc="upper left"); a[0].yaxis.set_major_formatter(num()); a[0].xaxis.set_major_formatter(num(1)); d = range(1, 15); q = [np.polynomial.Polynomial.fit(x, y, k) for k in d]
    a[1].plot(d, [((p(x) - y) ** 2).mean() for p in q], "o-", ms=3, color=B, label="Trên dữ liệu đã học"); a[1].plot(d, [((p(xt) - yt) ** 2).mean() for p in q], "o-", ms=3, color=O, label="Trên dữ liệu mới"); a[1].set_ylim(0, .8); a[1].set_xlabel("Bậc của mô hình"); a[1].set_title("Sai số bình phương", fontsize=9); a[1].legend(fontsize=7.5); a[1].yaxis.set_major_formatter(num(1)); save("khop_qua", f)


@fig
def cuon_chieu():
    f, ax = new(5.2, 2.0); ax.grid(False)
    for i in range(5):
        ax.barh(4 - i, 4 + i, left=0, color=B, alpha=.55, height=.55); ax.barh(4 - i, .5, left=4 + i, color="#c3cad2", height=.55); ax.barh(4 - i, 1, left=4.5 + i, color=O, height=.55)
    ax.set_yticks(range(5), [f"Vòng {5-i}" for i in range(5)]); ax.set_xticks(range(0, 11, 2)); ax.set_xlabel("Năm"); ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (B, "#c3cad2", O)], ["Học", "Bỏ trống", "Chấm"], loc="upper right", ncols=3, fontsize=8, bbox_to_anchor=(1, 1.25)); save("cuon_chieu", f)


@fig
def cay():
    f, ax = blank(5.2, 2.5, (0, 10), (0, 5.4)); boxes(ax, [(5, 4.6, "Đà 12 tháng > 10%?")], 3.3, .9, [B]); boxes(ax, [(2.6, 2.7, "Dao động > 40%?"), (7.4, 2.7, "P/E > 30?")], 2.9, .9, [B]); boxes(ax, [(1.1, .75, "−0,3%"), (3.7, .75, "+0,1%"), (6.3, .75, "+0,2%"), (8.9, .75, "+0,6%")], 1.5, .8, [O, G, G, G])
    for a, b, t in (((4.2, 4.15), (2.8, 3.2), "không"), ((5.8, 4.15), (7.2, 3.2), "có"), ((2.2, 2.25), (1.3, 1.2), "có"), ((3, 2.25), (3.6, 1.2), "không"), ((7, 2.25), (6.4, 1.2), "có"), ((7.8, 2.25), (8.7, 1.2), "không")): arrow(ax, a, b); ax.text((a[0] + b[0]) / 2 + (.12 if b[0] > a[0] else -.12), (a[1] + b[1]) / 2, t, ha="left" if b[0] > a[0] else "right", va="center", fontsize=7.5)
    save("cay", f)


@fig
def cum_bien_dong():
    t = pd.read_csv(LAB / "bien-dong/sp500_du_bao.csv", index_col=0, parse_dates=True)["2006":]; f, ax = new(5.2, 2.6); ax.plot(t["thuc_te"], color="#aeb7c1", lw=1.1, label="Thực tế trong 22 phiên sau đó"); ax.plot(t["har"], color=B, lw=1.1, label="HAR dự báo trước"); ax.yaxis.set_major_formatter(pct()); ax.set_ylabel("Dao động năm"); ax.legend(loc="upper center"); save("cum_bien_dong", f); print("har corr", t[["thuc_te", "har"]].corr().iloc[0, 1], t["thuc_te"].max())


@fig
def var_cvar():
    r = curves()["c"]; v = -r.quantile(.05); c = -r[r <= -v].mean(); f, ax = new(5.2, 2.4); b = np.linspace(-.06, .06, 81); ax.hist(r, b, color=B, alpha=.5); ax.hist(r[r <= -v], b, color=O); ax.axvline(-v, color=INK, ls="--", lw=1); ax.text(-v - .001, ax.get_ylim()[1] * .9, f"VaR 95% = {vn(v*100, 2)}%", ha="right"); ax.text(-v - .001, ax.get_ylim()[1] * .75, f"CVaR = {vn(c*100, 2)}%", ha="right"); ax.xaxis.set_major_formatter(pct()); ax.set_xlabel("Lãi ngày của danh mục 50 công ty lớn, 2011-2024"); ax.set_ylabel("Số ngày"); save("var_cvar", f); print("var", v, c)


@fig
def ket_cuc():
    t = pd.read_csv(LAB / "bien-dong/vi_du_outlook.csv"); t = t[t["lai_gia_dinh"] == .08].reset_index(drop=True); f, ax = new(5.2, 2.0)
    for i, r in t.iterrows():
        y = len(t) - 1 - i; ax.barh(y, r["q95"] - r["q05"], left=r["q05"], color=B, alpha=.25, height=.5); ax.barh(y, r["q75"] - r["q25"], left=r["q25"], color=B, alpha=.6, height=.5); ax.plot([r["q50"]] * 2, [y - .25, y + .25], color=INK)
    ax.set_yticks(range(len(t)), t["ky"][::-1]); ax.axvline(0, color=INK, lw=.8); ax.xaxis.set_major_formatter(pct()); ax.set_xlabel("Lãi lỗ, giả định lãi trung bình 8% một năm"); save("ket_cuc", f); print(t.round(3).to_string())


@fig
def thien_lech():
    t = pd.read_csv(LAB / "m/rui_ro.csv"); t = t[t["window"] == "kiểm"].pivot(index="set", columns="model", values="bias").loc[["phương sai nhỏ nhất", "mua/bán khống ngẫu nhiên", "mua ngẫu nhiên", "50 công ty lớn"]]; y = np.arange(4); f, ax = new(5.2, 2.3); ax.barh(y + .19, t["nhân tố"], .34, color=B, label="Mô hình nhân tố"); ax.barh(y - .19, t["Ledoit-Wolf"], .34, color=O, label="Ledoit-Wolf"); ax.axvline(1, color=INK, lw=1, ls="--"); ax.set_yticks(y, ["Danh mục đã tối ưu", "Mua/bán khống ngẫu nhiên", "50 mã ngẫu nhiên", "50 công ty lớn"]); ax.xaxis.set_major_formatter(num()); ax.set_xlabel("Dao động thật chia dự báo; 1 là đúng"); ax.legend(loc="center right"); ax.grid(axis="y", visible=False); save("thien_lech", f)


SRC = {"ngành": "Ngành", "beta": "Beta", "size": "Cỡ (công ty lớn)", "nonlinear_size": "Cỡ phi tuyến", "momentum": "Đà giá", "book_to_price": "Rẻ theo sổ sách", "liquidity": "Giao dịch sôi động", "chọn mã": "Chọn mã"}


@fig
def phan_ra():
    p = pd.read_csv(LAB / "m/phan_ra.csv"); g = p[(p["danh_muc"] == "50 công ty lớn trừ cả rổ") & (p["window"] == "kiểm")].set_index("nguồn")["mỗi năm"]; b = g[[k for k in SRC]].rename(SRC); b["Các nguồn nhỏ khác"] = abs(round(g.sum() - b.sum(), 5)); b = b.sort_values(); f, ax = new(5.2, 2.8); ax.barh(b.index, b, color=[B if v > 0 else O for v in b], height=.65); ax.axvline(0, color=INK, lw=.9)
    for i, v in enumerate(b): ax.text(v + (.0004 if v >= 0 else -.0004), i, vn(v * 100, 1) + "%", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(-.0115, .022); ax.xaxis.set_major_formatter(pct(1)); ax.grid(axis="y", visible=False); ax.set_xlabel("Đóng góp mỗi năm vào phần hơn cả rổ, 2018-2024"); save("phan_ra", f); print("phan ra", g.round(4).to_dict(), g.sum())


@fig
def luat_co_ban():
    n = np.arange(1, 1001); f, ax = new(5.2, 2.5)
    for q, c in ((.01, K), (.02, B), (.05, O)): ax.plot(n, q * np.sqrt(n), color=c, label=f"IC = {vn(q, 2)}")
    ax.set_xlabel("Số lần cược độc lập mỗi năm"); ax.set_ylabel("Tỷ số thông tin IR"); ax.xaxis.set_major_formatter(num()); ax.yaxis.set_major_formatter(num(1)); ax.legend(); save("luat_co_ban", f)


@fig
def so_doc_lap():
    n = np.arange(1, 301); f, ax = new(5.2, 2.4)
    for q, c in ((0, G), (.05, B), (.2, O)): ax.plot(n, n / (1 + (n - 1) * q), color=c, label=f"tương quan {vn(q, 2)}")
    ax.set_ylim(0, 60); ax.set_xlabel("Số tín hiệu đang có"); ax.set_ylabel("Tương đương độc lập"); ax.legend(loc="upper right"); save("so_doc_lap", f)


@fig
def tuong_quan_ho():
    c = pd.read_csv(LAB / "m/tuong_quan_ho.csv", index_col=0); o = [k for k in NAMES if k in c.index]; c = c.loc[o, o]; f, ax = new(5.2, 4.1); im = ax.imshow(c, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [O, "#eef0f2", B]), vmin=-1, vmax=1); ax.grid(False); ax.set_xticks(range(len(o)), [NAMES[k] for k in o], rotation=90, fontsize=7.5); ax.set_yticks(range(len(o)), [NAMES[k] for k in o], fontsize=7.5); f.colorbar(im, ax=ax, shrink=.75, format=num(1)); save("tuong_quan_ho", f)


@fig
def tim_kiem():
    t = pd.read_csv(LAB / "m/tin_hieu.csv"); f, ax = new(4.6, 2.9); ax.scatter(t["tìm"], t["kiểm"], s=11, color=B, alpha=.55, lw=0); ax.axhline(0, color=INK, lw=.8); ax.axvline(0, color=INK, lw=.8); ax.xaxis.set_major_formatter(num(1)); ax.yaxis.set_major_formatter(num(1)); ax.set_xlabel("Sharpe ở đoạn tìm, 2013-2017"); ax.set_ylabel("Sharpe ở đoạn kiểm, 2018-2024"); save("tim_kiem", f); print("tin hieu", len(t), t[["tìm", "kiểm"]].corr("spearman").iloc[0, 1])


@fig
def mua_ban_khong():
    c = (1 + pd.read_csv(LAB / "m/duong_lai.csv", index_col=0, parse_dates=True)[["ls", "lo", "core"]]).cumprod() * 10000; f, a = new(5.2, 2.5, ncols=2); a[0].plot(c["ls"], color=O, lw=1.1); a[0].set_title("Mua/bán khống trung hòa", fontsize=9); a[1].plot(c["core"], color=B, lw=1.2, label="50 công ty lớn"); a[1].plot(c["lo"], color=G, lw=1.2, label="Nghiêng theo tín hiệu"); a[1].set_yscale("log"); a[1].set_yticks([10000, 20000, 40000, 60000]); a[1].minorticks_off(); a[1].legend(fontsize=7.5); a[1].set_title("Chỉ mua", fontsize=9)
    for x in a: x.yaxis.set_major_formatter(num()); x.xaxis.set_major_locator(matplotlib.dates.YearLocator(4)); x.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    save("mua_ban_khong", f)


@fig
def day_chuyen():
    t = pd.read_csv(LAB / "m/day_chuyen.csv"); f, ax = new(5.2, 2.2); ax.plot(t["ic_tuan"], t["sharpe_truoc_phi"], "o-", color=K, label="Trước phí"); ax.plot(t["ic_tuan"], t["sharpe"], "o-", color=B, label="Sau phí"); ax.axhline(0, color=INK, lw=.8); ax.set_xticks([0, .01, .02, .03, .04]); ax.xaxis.set_major_formatter(num(2)); ax.yaxis.set_major_formatter(num()); ax.set_xlabel("IC cài sẵn mỗi tuần"); ax.set_ylabel("Sharpe thu được"); ax.legend(); save("day_chuyen", f)


@fig
def thanh_ly():
    x = np.array([1, 2, 3, 5, 10, 20]); m = .01; d = (1 / x - m) / (1 - m); f, ax = new(5.2, 2.2); ax.bar(range(6), d, color=O, width=.6); [ax.text(i, v + .015, vn(v * 100, 1 if v < .2 else 0) + "%", ha="center", fontsize=8.5) for i, v in enumerate(d)]; ax.set_xticks(range(6), [f"{k} lần" for k in x]); ax.set_ylim(0, 1.12); ax.yaxis.set_major_formatter(pct()); ax.grid(axis="x", visible=False); ax.set_xlabel("Đòn bẩy"); ax.set_ylabel("Giá giảm bao nhiêu thì cháy"); save("thanh_ly", f); print("thanh ly", dict(zip(x, d.round(4))))


@fig
def chuoi_bam():
    f, ax = blank(5.2, 1.6, (0, 10), (0, 3)); boxes(ax, [(1.7, 1.7, "Dòng 1\nmã trước: 0000\nmã này: a3f1"), (5, 1.7, "Dòng 2\nmã trước: a3f1\nmã này: 7c0e"), (8.3, 1.7, "Dòng 3\nmã trước: 7c0e\nmã này: e952")], 2.6, 1.7, [B]); arrow(ax, (3.02, 1.7), (3.68, 1.7)); arrow(ax, (6.32, 1.7), (6.98, 1.7)); ax.text(5, .35, "Sửa dòng 1 thì mã của nó đổi, dòng 2 không khớp nữa", ha="center", color="#b8450f"); save("chuoi_bam", f)


@fig
def lo_trinh():
    f, ax = blank(5.2, 2.7, (0, 10), (0, 6)); boxes(ax, [(1.75, 4.9, "Toán, xác suất,\nthống kê"), (5, 4.9, "Python, SQL,\ngit"), (8.25, 4.9, "Tài chính, kế toán,\nkinh tế lượng")], 2.95, 1.15, [B]); boxes(ax, [(5, 3, "Dự án nghiên cứu có kiểm định nghiêm túc")], 6.6, .95, [O]); boxes(ax, [(1.75, 1, "Quant Researcher"), (5, 1, "Risk, Portfolio\nAnalyst"), (8.25, 1, "Quant Developer,\nData")], 2.95, 1.1, [G])
    for x in (1.75, 5, 8.25): arrow(ax, (x, 4.3), (5 + (x - 5) * .7, 3.5)); arrow(ax, (5 + (x - 5) * .7, 2.5), (x, 1.58))
    save("lo_trinh", f)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
    print(len(list(OUT.glob("*.svg"))), "hình")
