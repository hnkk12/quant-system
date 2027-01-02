"""L1a, L1b: công ty lớn và nghiêng nhân tố, dữ liệu THÁNG của thư viện Kenneth French.

    python -m lab.lich_su do     L1a, chỉ đo
    python -m lab.lich_su tim    L1b, 8 bản trên Mỹ 1963-2004, ghi KHOA_L1b.json (tối đa 2 bản)
    python -m lab.lich_su kiem   L1b, chỉ chạy đúng bản đã khóa: Mỹ 2005-11/2024 và 4 vùng ngoài Mỹ

Luật chọn (viết trước khi chạy `tim`): sau phí 10 bps, bản phải hơn thị trường cả Sharpe lẫn CAGR trong đoạn TÌM;
xếp theo Sharpe, lấy tối đa 2. Lãi của file French tại tháng t đã là lãi TRONG tháng t của danh mục lập trước đó.
"""
import io
import json
import sys
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

from data import fetch
from data.config import ROOT
from evaluation.statistics import bootstrap_sharpe

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
RAW, OUT = "lab_lich-su", ROOT / "report" / "lab" / "lich-su"
END = pd.Period("2024-11", "M")  # luật cứng 1
FIND, CHECK, ABROAD = ("1963-07", "2004-12"), ("2005-01", "2024-11"), ("1990-11", "2024-11")
REGIONS = {"US": "", "Developed_ex_US": "Developed_ex_US_", "Europe": "Europe_", "Japan": "Japan_",
           "Asia_Pacific_ex_Japan": "Asia_Pacific_ex_Japan_"}
SORTS = {"momentum": ("Prior_12_2", "BIG HiPRIOR", "ME5 PRIOR4"), "profit": ("OP", "BIG HiOP", "ME5 OP4"),
         "value": ("BE-ME", "BIG HiBM", "ME5 BM4"), "invest": ("INV", "BIG LoINV", "ME5 INV2")}
US_FILES = {("6", "BE-ME"): "6_Portfolios_2x3", ("25", "BE-ME"): "25_Portfolios_5x5",
            ("6", "OP"): "6_Portfolios_ME_OP_2x3", ("25", "OP"): "25_Portfolios_ME_OP_5x5",
            ("6", "INV"): "6_Portfolios_ME_INV_2x3", ("25", "INV"): "25_Portfolios_ME_INV_5x5"}
TURNOVER = {"momentum": 3.0, "profit": 1.0, "value": 1.0, "invest": 1.0, "market": 0.0}  # vòng quay một chiều/năm, giả định
BPS = {"US": 10}
FOUR = ["momentum", "profit", "value", "invest"]


def mix(names, market=0.0):
    w = {n: (1 - market) / len(names) for n in names}
    return w | ({"market": market} if market else {})


VARIANTS = {"da_tang": mix(["momentum"]), "loi_nhuan": mix(["profit"]), "gia_tri": mix(["value"]),
            "than_trong": mix(["invest"]), "da_tang+loi_nhuan": mix(["momentum", "profit"]), "ca_bon": mix(FOUR),
            "50tt+da_tang+loi_nhuan": mix(["momentum", "profit"], 0.5), "50tt+ca_bon": mix(FOUR, 0.5)}


# ---------- đọc ----------
def parse(text):
    """Mọi khối của một file French: danh sách (tiêu đề, bảng). Chưa đổi đơn vị; mã thiếu thành NaN."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if not lines[i].lstrip().startswith(","):
            i += 1
            continue
        title, columns, rows = lines[i - 1].strip() if i else "", [c.strip() for c in lines[i].split(",")[1:]], {}
        i += 1
        while i < len(lines) and lines[i].split(",")[0].strip().isdigit():
            key, *values = lines[i].split(",")
            rows[key.strip()] = [float(v) for v in values]
            i += 1
        table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
        out.append((title, table.where(table > -99)))
    return out


@lru_cache(None)
def blocks(file):
    path = fetch.fetch(f"{RAW}/{file}_CSV.zip", f"{BASE}{file}_CSV.zip", per_second=2)
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
        return parse(z.read(z.namelist()[0]).decode("latin-1"))


def monthly(file, *words, end=END):
    """Khối THÁNG đầu tiên có tiêu đề chứa đủ `words`, cắt tại `end`. Lãi vẫn là %."""
    for title, table in blocks(file):
        if all(w.lower() in title.lower() for w in words) and len(table.index[0]) == 6:
            table = table.set_axis(pd.PeriodIndex([f"{k[:4]}-{k[4:]}" for k in table.index], freq="M"))
            return table[table.index <= end]
    raise KeyError((file, words))


def sort_file(region, sort, size="6"):
    if region == "US":
        return US_FILES.get((size, sort), f"{size}_Portfolios_ME_{sort}")
    return f"{REGIONS[region]}{size}_Portfolios_ME_{sort}"


def market(region):
    """Lãi tháng (thập phân) của thị trường và lãi suất phi rủi ro; ngoài Mỹ tính bằng USD, rf là T-bill Mỹ."""
    f = monthly("F-F_Research_Data_Factors" if region == "US" else f"{REGIONS[region]}3_Factors") / 100
    return pd.DataFrame({"market": f["Mkt-RF"] + f["RF"], "rf": f["RF"]})


def sleeves(region, cell="big"):
    """Bốn rổ Big + thị trường + rf. cell: big (2x3) | q5 (ô lớn nhất, đặc tính tốt nhất của 5x5) | q45 (hai ô tốt nhất)."""
    out = market(region)
    for name, (sort, column, next_column) in SORTS.items():
        t = monthly(sort_file(region, sort, "6" if cell == "big" else "25"), "value", "weight", "returns") / 100
        out[name] = t[column] if cell != "q45" else t[[column, next_column]].mean(axis=1, skipna=False)
    return out


def big_group(region, first=3, size="6"):
    """Cả nhóm Big (hoặc ngũ phân vị lớn nhất) gộp theo vốn hóa đầu tháng = số mã × vốn hóa trung bình."""
    file = sort_file(region, "BE-ME", size)
    r = monthly(file, "value", "weight", "returns") / 100
    n = monthly(file, "number of firms")
    try:
        cap = monthly(file, "firm size")
    except KeyError:
        cap = monthly(file, "market cap")
    w = (n * cap).iloc[:, first:].where(r.iloc[:, first:].notna())
    return (r.iloc[:, first:] * w).sum(axis=1, min_count=1) / w.sum(axis=1)


# ---------- tính ----------
def simulate(table, weights, bps, mult=1.0, rebalance=1):
    """Lãi tháng sau phí: phí nội bộ rổ (mua + bán theo vòng quay giả định) + phí cân lại giữa các rổ."""
    names, target = list(weights), np.array(list(weights.values()))
    r, cost = table[names].to_numpy(), mult * bps / 1e4
    if np.isnan(r).any():
        raise ValueError("thiếu lãi trong cửa sổ")
    internal = np.array([TURNOVER[n] for n in names]) * 2 * cost / 12
    held, out = np.zeros(len(names)), []
    for i, row in enumerate(r):
        trade = 0.0
        if i % rebalance == 0:
            trade, held = np.abs(target - held).sum() * cost, target
        gross = 1 + row - internal
        total = held @ gross
        out.append((1 - trade) * total - 1)
        held = held * gross / total
    return pd.Series(out, index=table.index)


def stats(r, rf):
    r, rf = r.dropna(), rf.reindex(r.dropna().index)
    curve = np.concatenate([[1.0], (1 + r).cumprod()])
    x = r - rf
    return {"cagr": curve[-1] ** (12 / len(r)) - 1, "vol": r.std() * 12 ** .5, "sharpe": x.mean() / x.std() * 12 ** .5,
            "max_drawdown": -(curve / np.maximum.accumulate(curve) - 1).min(), "months": len(r)}


def newey_west(x, y=None, lags=6):
    """t Newey-West của trung bình x, hoặc của alpha khi hồi quy x theo y. Trả (hệ số/năm, t, beta)."""
    x = np.asarray(x, float)
    A = np.ones((len(x), 1)) if y is None else np.column_stack([np.ones(len(x)), np.asarray(y, float)])
    b = np.linalg.lstsq(A, x, rcond=None)[0]
    u = A * (x - A @ b)[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    inv = np.linalg.inv(A.T @ A)
    return b[0] * 12, b[0] / np.sqrt((inv @ S @ inv)[0, 0]), (b[1] if y is not None else np.nan)


def versus(r, table):
    """Chỉ số của r và so với thị trường cùng cửa sổ."""
    r = r.dropna()
    m, rf = table["market"].reindex(r.index), table["rf"].reindex(r.index)
    a, b = stats(r, rf), stats(m, rf)
    boot = bootstrap_sharpe(r - rf, 12, m - rf, block=12, n_boot=10000)
    active = r - m
    alpha, t_alpha, beta = newey_west(r - rf, m - rf)
    return a | {"mkt_cagr": b["cagr"], "mkt_sharpe": b["sharpe"], "mkt_max_drawdown": b["max_drawdown"],
                "d_cagr": a["cagr"] - b["cagr"], "d_sharpe": a["sharpe"] - b["sharpe"],
                "d_sharpe_low": boot["diff_low"], "d_sharpe_high": boot["diff_high"], "p_1phia": boot["p_diff_le_0"],
                "te": active.std() * 12 ** .5, "ir": active.mean() / active.std() * 12 ** .5,
                "t_active": newey_west(active)[1], "alpha": alpha, "t_alpha": t_alpha, "beta": beta}


def lose_rates(r, m, years=(1, 3, 5, 10), n_boot=4000, seed=0):
    """Tỷ lệ kỳ nắm giữ mà r kém m: cửa sổ trượt (chồng lấn), cửa sổ rời nhau, và bootstrap khối 24 tháng theo cặp."""
    d = (np.log1p(r) - np.log1p(m)).dropna().to_numpy()
    rng, out = np.random.default_rng(seed), []
    for y in years:
        h = 12 * y
        if len(d) < 2 * h:
            continue
        c = np.concatenate([[0], d.cumsum()])
        roll, apart = c[h:] - c[:-h], np.array([d[i:i + h].sum() for i in range(0, len(d) - h + 1, h)])
        size = min(24, h)
        starts = rng.integers(0, len(d), (n_boot, -(-h // size)))
        sample = d[(starts[:, :, None] + np.arange(size)) % len(d)].reshape(n_boot, -1)[:, :h].sum(axis=1)
        out.append({"years": y, "p_thua_truot": (roll < 0).mean(), "n_truot": len(roll),
                    "p_thua_roi": (apart < 0).mean(), "n_roi": len(apart), "p_thua_bootstrap": (sample < 0).mean(),
                    "chenh_nam_xau_nhat": np.expm1(roll.min() / y), "chenh_nam_trung_vi": np.expm1(np.median(roll) / y)})
    return pd.DataFrame(out)


def by_decade(r, table):
    rows = []
    for d, part in r.dropna().groupby(r.dropna().index.year // 10 * 10):
        m, rf = table["market"].reindex(part.index), table["rf"].reindex(part.index)
        a, b = stats(part, rf), stats(m, rf)
        rows.append({"decade": f"{d}s", "from": str(part.index[0]), "to": str(part.index[-1]), **a,
                     "mkt_cagr": b["cagr"], "mkt_sharpe": b["sharpe"], "d_cagr": a["cagr"] - b["cagr"],
                     "d_sharpe": a["sharpe"] - b["sharpe"]})
    return pd.DataFrame(rows)


def holm(p):
    p = pd.Series(p)
    order = p.sort_values()
    adj = (order * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return adj.reindex(p.index)


def write(table, name):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / name, index=False, float_format="%.6f")


def log(rows):
    """Sổ thử: khóa (name, config, window) trùng thì thay, không xóa dòng khác."""
    path, new = OUT / "trials.csv", pd.DataFrame(rows)[["name", "config", "window", "sharpe", "cagr", "max_drawdown", "ghi_chu"]]
    if path.exists():
        new = pd.concat([pd.read_csv(path), new]).drop_duplicates(["name", "config", "window"], keep="last")
    write(new, "trials.csv")


def curves(series, name):
    write(pd.DataFrame(series).rename_axis("month").reset_index().assign(month=lambda d: d["month"].astype(str)), name)


# ---------- việc ----------
def measure():
    groups, tables = {}, {r: market(r) for r in REGIONS}
    size = monthly("Portfolios_Formed_on_ME", "value", "weight", "returns") / 100
    for column, name in (("Hi 10", "top10"), ("Hi 20", "top20"), ("Hi 30", "top30")):
        groups[("US", name)] = size[column]
    for region in list(REGIONS)[1:]:
        groups[(region, "big")] = big_group(region)
        groups[(region, "me5")] = big_group(region, 20, "25")  # thêm ngoài đăng ký: chỉ để đo
    main, lose, decade = [], [], []
    for (region, name), r in groups.items():
        tag, t = {"region": region, "group": name}, tables[region]
        main.append(tag | {"from": str(r.index[0]), "to": str(r.index[-1])} | versus(r, t))
        lose.append(lose_rates(r, t["market"].reindex(r.index)).assign(**tag))
        decade.append(by_decade(r, t).assign(**tag))
        if region == "US":
            for a, b in (("1926-07", "1963-06"), ("1963-07", "2004-12"), ("2005-01", "2024-11"), ("1926-07", "2010-12")):
                part = r.loc[a:b]
                main.append(tag | {"from": a, "to": b} | versus(part, t))
    main = pd.DataFrame(main)
    write(main, "L1a_vung.csv"), write(pd.concat(lose), "L1a_xac_suat_thua.csv"), write(pd.concat(decade), "L1a_thap_ky.csv")
    curves({f"{a}|{b}": r for (a, b), r in groups.items()} | {f"{k}|{c}": t[c] for k, t in tables.items() for c in t},
           "curves_L1a.csv")
    log([{"name": f"L1a_{x.region}_{x.group}", "config": x.group, "window": f"{x['from']}..{x.to}", "sharpe": x.sharpe,
          "cagr": x.cagr, "max_drawdown": x.max_drawdown, "ghi_chu": "đo, chưa trừ phí"} for _, x in main.iterrows()])
    print(main.round(3).to_string())


def run(region, name, window, mult=1.0, cell="big", weights=None, rebalance=1):
    t = sleeves(region, cell).loc[window[0]:window[1]]
    return simulate(t, weights or VARIANTS[name], BPS.get(region, 20), mult, rebalance), t


def find():
    rows, lines = [], {}
    for name in VARIANTS:
        for mult in (0.0, 1.0, 2.0):
            r, t = run("US", name, FIND, mult)
            rows.append({"variant": name, "fee_mult": mult} | versus(r, t))
            if mult == 1:
                lines[name] = r
    table = pd.DataFrame(rows)
    write(table, "L1b_tim.csv")
    curves(lines | {"market": t["market"], "rf": t["rf"]}, "curves_L1b_tim.csv")
    log([{"name": f"L1b_{x.variant}", "config": f"{json.dumps(VARIANTS[x.variant])} phi x{x.fee_mult:g}", "window": "TIM US 1963-07..2004-12",
          "sharpe": x.sharpe, "cagr": x.cagr, "max_drawdown": x.max_drawdown, "ghi_chu": ""} for _, x in table.iterrows()])
    base = table[(table.fee_mult == 1) & (table.d_sharpe > 0) & (table.d_cagr > 0)].sort_values("sharpe", ascending=False)
    chosen = {n: VARIANTS[n] for n in base.variant[:2]}
    lock = OUT / "KHOA_L1b.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8"))["variants"] != chosen:
        raise SystemExit("Bản khóa đã có và khác kết quả này: không ghi đè.")
    lock.write_text(json.dumps({"variants": chosen, "rule": "Sharpe cao nhất sau phí 10 bps, hơn thị trường cả Sharpe và CAGR, TÌM 1963-07..2004-12",
                                "turnover": TURNOVER, "bps": {"US": 10, "khac": 20}, "rebalance_months": 1}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(table[table.fee_mult == 1].round(3).to_string(), "\nKHÓA:", chosen)


def neighbors(name):
    """Bản lân cận của một bản đã khóa: (nhãn, tham số cho run)."""
    w = VARIANTS[name]
    out = [("o_5x5_tot_nhat", {"cell": "q5"}), ("o_5x5_hai_tot_nhat", {"cell": "q45"}), ("can_lai_12_thang", {"rebalance": 12})]
    inner = [n for n in w if n != "market"]
    if "market" in w:
        out += [(f"thi_truong_{s:.0%}", {"weights": mix(inner, s)}) for s in (0.4, 0.6)]
    else:
        out += [("them_20%_thi_truong", {"weights": mix(inner, 0.2)})]
    if len(inner) == 2:
        rest = 1 - w.get("market", 0)
        extra = {"market": w["market"]} if "market" in w else {}
        out += [(f"{inner[0]}_{s:.0%}", {"weights": {inner[0]: rest * s, inner[1]: rest * (1 - s)} | extra}) for s in (0.4, 0.6)]
    if len(inner) == 4:
        rest = 1 - w.get("market", 0)
        extra = {"market": w["market"]} if "market" in w else {}
        out += [(f"bo_{d}", {"weights": {n: rest / 3 for n in inner if n != d} | extra}) for d in inner]
    return out


def check():
    chosen = json.loads((OUT / "KHOA_L1b.json").read_text(encoding="utf-8"))["variants"]
    main, near, lose, decade, lines, trials = [], [], [], [], {}, []
    for name, w in chosen.items():
        assert VARIANTS[name] == w, "bản đã khóa bị sửa"
        for region in REGIONS:
            window = CHECK if region == "US" else ABROAD
            tag = {"variant": name, "region": region}
            for mult in (0.0, 1.0, 2.0):
                r, t = run(region, name, window, mult)
                main.append(tag | {"window": "..".join(window), "fee_mult": mult} | versus(r, t))
                trials.append(main[-1] | {"name": f"L1b_{name}", "config": f"{region} phi x{mult:g}"})
                if mult == 1:
                    lose.append(lose_rates(r, t["market"]).assign(**tag)), decade.append(by_decade(r, t).assign(**tag))
                    lines |= {f"{region}|{name}": r, f"{region}|market": t["market"], f"{region}|rf": t["rf"]}
            for label, kw in neighbors(name):
                r, t = run(region, name, window, **kw)
                near.append(tag | {"lan_can": label} | versus(r, t))
                trials.append(near[-1] | {"window": "..".join(window), "name": f"L1b_{name}_{label}", "config": f"{region} lân cận"})
    main, near = pd.DataFrame(main), pd.DataFrame(near)
    for m in (1.0, 2.0):
        mask = main.fee_mult == m
        main.loc[mask, "p_holm"] = holm(main.loc[mask, "p_1phia"])
    write(main, "L1b_kiem.csv"), write(near, "L1b_lan_can.csv"), write(pd.concat(lose), "L1b_xac_suat_thua.csv")
    write(pd.concat(decade), "L1b_thap_ky.csv"), curves(lines, "curves_L1b_kiem.csv")
    log([x | {"ghi_chu": "bản đã khóa" if "phi" in x["config"] else "chỉ đo độ nhạy"} for x in trials])
    print(main.round(3).to_string()), print(near[["variant", "region", "lan_can", "d_sharpe", "d_cagr"]].round(3).to_string())


if __name__ == "__main__":
    {"do": measure, "tim": find, "kiem": check}[sys.argv[1]]()
