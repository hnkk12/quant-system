"""Tự kiểm L1: lệch tháng, nhầm cột, đơn vị %, và đối chiếu số đã công bố. `python -m lab.lich_su_kiem`"""
import pandas as pd

from alpha import factor
from lab import lich_su as L
from lab import lich_su_ml as M

# Fama & French 2012 (JFE 105), bảng 1, 11/1990-3/2011: thị trường TB/độ lệch, WML TB/độ lệch, %/tháng
PUBLISHED = {"Europe": (.56, 4.95, .92, 4.26), "Japan": (-.12, 6.03, .08, 4.74), "Asia_Pacific_ex_Japan": (.86, 6.14, .69, 4.81)}


def spread(table):
    return (table.iloc[:, 2] + table.iloc[:, 5] - table.iloc[:, 0] - table.iloc[:, 3]) / 2


def yearly(r):
    return ((1 + r).groupby(r.index.year).prod() - 1) * 100


def main():
    rows = []
    add = lambda text, corr=None, gap=None: rows.append({"kiem": text, "corr": corr, "chenh_lon_nhat": gap})
    daily = factor.load("2024-11-30")
    daily = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    month = L.sleeves("US").loc["1963-07":]
    returns, _ = M.load()
    prior = L.monthly("6_Portfolios_ME_Prior_12_2", "value", "weight", "returns") / 100
    french = {"BM": L.monthly("F-F_Research_Data_Factors")["HML"] / 100, "Mom12m": spread(prior)}
    for k in (-1, 0, 1):
        for a in L.FOUR:
            x, y = daily[a].reindex(month.index), month[a].shift(k)
            add(f"rổ {a}: file ngày gộp tháng so file tháng, lệch {k} tháng", x.corr(y), (x - y).abs().max())
        for name, f in french.items():
            add(f"OSAP {name} so nhân tố French, lệch {k} tháng", returns[name].corr(f.shift(k)))
    for region in L.REGIONS:
        window = L.CHECK if region == "US" else L.ABROAD
        r, t = L.run(region, "ca_bon", window)
        x = t[L.FOUR].mean(axis=1) - 1.5 * 2 * L.BPS.get(region, 20) / 1e4 / 12
        hand, code = (1 + x).prod() ** (12 / len(x)) - 1, L.stats(r, t["rf"])["cagr"]
        add(f"ca_bon {region}: CAGR tính tay {hand:.4%} so mã {code:.4%} (tay bỏ phí cân lại giữa rổ)", gap=hand - code)
    annual = [t for _, t in L.blocks("F-F_Research_Data_Factors") if len(t.index[0]) == 4][0]
    mine = yearly(L.market("US")["market"])
    add("thị trường Mỹ gộp năm so khối năm French 1927-2023 (điểm %)",
        gap=max(abs(mine[int(k)] - v["Mkt-RF"] - v["RF"]) for k, v in annual.iterrows() if int(k) <= 2023))
    for region, (m, ms, w, ws) in PUBLISHED.items():
        wml = spread(L.monthly(L.sort_file(region, "Prior_12_2"), "value", "weight", "returns")).loc["1990-11":"2011-03"]
        x = (L.market(region)["market"] - L.market(region)["rf"]).loc["1990-11":"2011-03"] * 100
        add(f"FF 2012 bảng 1 {region}: MKT {m}/{ms}, WML {w}/{ws}; tính được MKT {x.mean():.2f}/{x.std():.2f}, WML {wml.mean():.2f}/{wml.std():.2f}",
            gap=max(abs(x.mean() - m), abs(wml.mean() - w)))
    table = pd.DataFrame(rows)
    L.write(table, "tu_kiem.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
