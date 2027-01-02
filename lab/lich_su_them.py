"""Phần đo thêm sau khi L1b đã mở KIỂM (không dùng để chọn lại): phí hòa vốn, gộp ba vùng rời nhau, so lõi 50, số năm cần, PBO.

    python -m lab.lich_su_them
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from data.config import ROOT
from evaluation.statistics import bootstrap_sharpe, deflated_sharpe, pbo
from lab import lich_su as L


def break_even(region, name, window):
    """Phí mỗi đơn vị giao dịch (bps) làm phần hơn CAGR về 0; dò nhị phân."""
    t = L.sleeves(region).loc[window[0]:window[1]]
    goal = L.stats(t["market"], t["rf"])["cagr"]
    edge = lambda bps: L.stats(L.simulate(t, L.VARIANTS[name], bps), t["rf"])["cagr"] - goal
    if edge(0) <= 0:
        return 0.0
    low, high = 0.0, 500.0
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if edge(mid) > 0 else (low, mid)
    return low


def main():
    chosen = json.loads((L.OUT / "KHOA_L1b.json").read_text(encoding="utf-8"))["variants"]
    rows, pooled = [], []
    for name in chosen:
        diff, market, rf = [], [], None
        for region in L.REGIONS:
            window = L.CHECK if region == "US" else L.ABROAD
            r, t = L.run(region, name, window)
            active = r - t["market"]
            need = ((norm.ppf(.95) + norm.ppf(.8)) * active.std() / active.mean()) ** 2 / 12 if active.mean() > 0 else np.inf
            rows.append({"variant": name, "region": region, "phi_hoa_von_bps": break_even(region, name, window),
                         "hon_tb_nam": active.mean() * 12, "te": active.std() * 12 ** .5, "so_nam_can_t_1phia_5pt_suc_manh_80": need,
                         "so_nam_da_co": len(r) / 12})
            if region in ("Europe", "Japan", "Asia_Pacific_ex_Japan"):
                diff.append(r), market.append(t["market"])
                rf = t["rf"]
        for label, cut in (("1990-11..2024-11", slice(None)), ("1990-11..2011-03", slice("1990-11", "2011-03")), ("2011-04..2024-11", slice("2011-04", "2024-11"))):
            r, m = pd.concat(diff, axis=1).mean(axis=1).loc[cut], pd.concat(market, axis=1).mean(axis=1).loc[cut]
            pooled.append({"variant": name, "window": label} | L.versus(r, pd.DataFrame({"market": m, "rf": rf.loc[cut]})))
    L.write(pd.DataFrame(rows), "L1b_phi_hoa_von.csv"), L.write(pd.DataFrame(pooled), "L1b_gop_ba_vung.csv")

    big, table = L.monthly("Portfolios_Formed_on_ME", "value", "weight", "returns")["Hi 10"] / 100, L.market("US")
    L.write(pd.DataFrame([{"region": "US", "group": "top10", "from": a, "to": b} | L.versus(big.loc[a:b], table)
                          for a, b in (("1926-07", "2011-04"), ("2005-01", "2011-04"), ("2011-05", "2024-09"))]), "L1a_top10_truoc_sau_2011.csv")

    core = pd.read_csv(ROOT / "report" / "methods_N7_curves.csv", parse_dates=["date"]).set_index("date")[["c", "sp500"]]
    core = ((1 + core).groupby(core.index.to_period("M")).prod() - 1).loc["2011-05":"2024-09"]
    out, rf = [], L.market("US")["rf"].reindex(core.index)
    lines = {"loi_50": core["c"], "sp500": core["sp500"], "thi_truong": L.market("US")["market"].reindex(core.index),
             "top10_ME": L.monthly("Portfolios_Formed_on_ME", "value", "weight", "returns")["Hi 10"].reindex(core.index) / 100}
    lines |= {n: L.run("US", n, L.CHECK)[0].reindex(core.index) for n in chosen}
    for name, r in lines.items():
        b = bootstrap_sharpe(r - rf, 12, core["c"] - rf, block=12, n_boot=10000)
        out.append({"name": name, "window": "2011-05..2024-09"} | L.stats(r, rf) | {"d_sharpe_vs_loi50": b["diff"], "p_1phia_vs_loi50": b["p_diff_le_0"],
                                                                                     "corr_loi50": r.corr(core["c"])})
    L.write(pd.DataFrame(out), "L1b_so_loi50.csv")

    find = pd.read_csv(L.OUT / "curves_L1b_tim.csv").set_index("month")
    excess = find[list(L.VARIANTS)].sub(find["rf"], axis=0)
    over = find[list(L.VARIANTS)].sub(find["market"], axis=0)
    summary = [{"do": "PBO 8 bản, Sharpe tuyệt đối, TÌM", "gia_tri": pbo(excess)["pbo"]},
               {"do": "PBO 8 bản, lãi vượt thị trường, TÌM", "gia_tri": pbo(over)["pbo"]}]
    ir = over.mean() / over.std() * 12 ** .5
    for n in chosen:
        summary.append({"do": f"DSR lãi vượt thị trường của {n}, TÌM, 8 lần thử", "gia_tri": deflated_sharpe(over[n], ir, 12)["dsr"]})
    L.write(pd.DataFrame(summary), "L1b_pbo.csv")
    for f in ("L1b_phi_hoa_von", "L1b_gop_ba_vung", "L1b_so_loi50", "L1b_pbo"):
        print(pd.read_csv(L.OUT / f"{f}.csv").round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
