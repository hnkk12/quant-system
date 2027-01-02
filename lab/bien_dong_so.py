"""python -m lab.bien_dong_so. Gộp mọi cấu hình L3 đã chạy vào report/lab/bien-dong/trials.csv. L3a, L3b không có Sharpe nên để trống, số đo ghi ở ghi_chu.
Thêm các bảng phụ cho báo cáo: độ lệch giữa seed LSTM, bản bỏ 1-3/2020 (chỉ mô tả, không dùng để chọn), ví dụ outlook."""
import json

import numpy as np
import pandas as pd

from evaluation import methods as M
from lab import bien_dong as B
from lab import bien_dong_l3a as L
from lab.bien_dong_l3a import OUT, TMP


def seeds():
    rows = []
    name = json.loads((OUT / "khoa_l3a.json").read_text(encoding="utf-8"))["khoa"]["lstm"]
    for phase in ("tim", "kiem"):
        a = pd.read_parquet(TMP / f"actual_{phase}.parquet").merge(pd.read_parquet(TMP / f"pred_{name}_{phase}.parquet"))
        for scope, g in a[a["actual"] > 0].groupby("scope"):
            v = {c: L.qlike(g["actual"], g[c]).groupby(g["date"]).mean().mean() for c in ["pred", *[f"s{i}" for i in range(5)]]}
            rows.append({"doan": phase, "nhom": scope, "mo_hinh": name, "trung_binh_5_seed": v.pop("pred"), **v, "do_lech_seed": np.std(list(v.values()), ddof=1)})
    pd.DataFrame(rows).to_csv(OUT / "lstm_seed.csv", index=False, float_format="%.5f")


def covid():
    m = pd.read_csv(OUT / "qlike_theo_thang.csv")
    m = m[m["thang"] >= "2018"]
    rows = []
    for scope, g in m.groupby("nhom"):
        x = g.set_index("thang").drop(columns="nhom")
        calm = x[~x.index.isin(["2020-01", "2020-02", "2020-03"])]
        for c in x:
            rows.append({"nhom": scope, "mo_hinh": c, "qlike_thang_2020_02": x.loc["2020-02", c], "tb_thang": x[c].mean(), "tb_thang_bo_1_3_2020": calm[c].mean(),
                         "ti_le_thang_hon_har": (x[c] < x["har"]).mean()})
    pd.DataFrame(rows).to_csv(OUT / "qlike_kiem_phu.csv", index=False, float_format="%.5f")


def example():
    p, members = M.prices(("date", "symbol", "adj_close")), M.Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    weights = L.core_targets(p, members, wide)
    old = pd.read_csv(M.ROOT / "report" / "methods_N7_curves.csv", index_col=0, parse_dates=True)["c"]
    print("lệch lớn nhất so đường lõi 50 của N7:", float((M.simulate(weights, wide) - old).abs().max()))
    r = L.held(wide, weights[max(weights)])
    pd.concat([B.outlook(r, mean=m) for m in (0.06, 0.08, 0.10)]).rename_axis("ky").reset_index().assign(tinh_toi=r.index[-1].date()).to_csv(
        OUT / "vi_du_outlook.csv", index=False)


def main():
    seeds()
    covid()
    example()
    parts = []
    for name, window in (("qlike_tim", "TIM"), ("qlike_kiem", "KIEM 2018-2024")):
        for r in pd.read_csv(OUT / f"{name}.csv").to_dict("records"):
            p = f", DM p {r['dm_p']:.4f}" if pd.notna(r.get("dm_p")) else ""
            parts.append({"name": f"L3a-{r['mo_hinh']}-{r['nhom']}", "config": r["ho"], "window": f"{window} {r['tu']}..{r['den']}",
                          "ghi_chu": f"QLIKE {r['qlike']:.4f}, ti so HAR {r['ti_so_har']:.3f}{p}"})
    for name in ("bao_phu_tim", "bao_phu"):
        for r in pd.read_csv(OUT / f"{name}.csv").to_dict("records"):
            sample = "french_1931-2004 TIM" if name == "bao_phu_tim" else r["mau"]
            parts.append({"name": f"L3b-{r['cach']}-{r['ky']}", "config": f"lai gia dinh {r['lai_gia_dinh']}", "window": sample,
                          "ghi_chu": f"CRPS {r['crps']:.5f}, bao phu 80%: {r['bao_phu_80']:.3f}, {'dat' if r['dat_holm'] else 'khong dat'}"})
    out = pd.concat([pd.DataFrame(parts), pd.read_csv(TMP / "trials_l3c.csv")], ignore_index=True)
    out[["name", "config", "window", "sharpe", "cagr", "max_drawdown", "ghi_chu"]].to_csv(OUT / "trials.csv", index=False, float_format="%.5f")
    print(len(out), "dòng;", out["name"].str[:3].value_counts().to_dict())


if __name__ == "__main__":
    main()
