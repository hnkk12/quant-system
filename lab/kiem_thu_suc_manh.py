"""L4d: cần bao nhiêu năm để chứng minh lõi 50 hơn S&P 500 1%, 2%, 3%/năm. `python -m lab.kiem_thu_suc_manh` (chạy sau kiem_thu_dong_gop)"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from lab.kiem_thu import OUT


def main():
    C = pd.read_csv(OUT / "duong_lai.csv", index_col=0, parse_dates=True)
    logs = np.log(C)
    day = logs["loi50"].diff().dropna() - logs["sp500"].diff().dropna()
    month = logs.groupby([C.index.year, C.index.month]).last().diff().dropna()
    m = (month["loi50"] - month["sp500"]).to_numpy()
    year = logs.groupby(C.index.year).last().diff().dropna()
    te = {"ngày": day.std() * 252 ** .5, "tháng": m.std(ddof=1) * 12 ** .5, "năm": (year["loi50"] - year["sp500"]).std(ddof=1)}
    print("độ lệch bám:", {k: round(float(v), 4) for k, v in te.items()}, "chênh log/năm", round(m.mean() * 12, 4), "t tháng", round(m.mean() / m.std(ddof=1) * len(m) ** .5, 2))
    use = te["tháng"]
    rng = np.random.default_rng(1)
    centered = m - m.mean()
    rows, need = [], []
    for edge in (0.01, 0.02, 0.03):
        for years in (1, 2, 3, 5, 7, 10, 14, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120):
            n = years * 12
            # khối 6 tháng vòng từ chênh lệch thật đã trừ trung bình, cộng lợi thế thật
            idx = (rng.integers(0, len(m), (4000, int(np.ceil(n / 6)), 1)) + np.arange(6)).reshape(4000, -1)[:, :n] % len(m)
            x = centered[idx] + edge / 12
            t = x.mean(1) / x.std(1, ddof=1) * n ** .5 if n > 1 else np.zeros(4000)
            rows.append({"loi_the_nam": edge, "so_nam": years, "suc_manh_ly_thuyet": norm.cdf(edge * years ** .5 / use - norm.ppf(.95)),
                         "suc_manh_mo_phong": float((t > norm.ppf(.95)).mean()), "xac_suat_van_thua_sp500": norm.cdf(-edge * years ** .5 / use)})
        for power in (.5, .8, .9):
            z1, z2, zh = norm.ppf(.95) + norm.ppf(power), norm.ppf(.975) + norm.ppf(power), norm.ppf(1 - .05 / 352) + norm.ppf(power)
            need.append({"loi_the_nam": edge, "suc_manh": power, "so_nam_1_phia_5pct": (z1 * use / edge) ** 2, "so_nam_2_phia_5pct": (z2 * use / edge) ** 2,
                         "so_nam_sau_hieu_chinh_352_ban": (zh * use / edge) ** 2})
    pd.DataFrame(rows).assign(do_lech_bam=use).to_csv(OUT / "power.csv", index=False, float_format="%.5f", encoding="utf-8")
    need = pd.DataFrame(need)
    need.to_csv(OUT / "power_so_nam.csv", index=False, float_format="%.2f", encoding="utf-8")
    print(need.round(1).to_string())
    p = pd.DataFrame(rows)
    print(p.pivot(index="so_nam", columns="loi_the_nam", values="suc_manh_ly_thuyet").round(2).join(
        p.pivot(index="so_nam", columns="loi_the_nam", values="suc_manh_mo_phong").round(2), rsuffix="_mp").to_string())
    print("lợi thế nhỏ nhất phát hiện được với 14 năm, 80%:", (norm.ppf(.95) + norm.ppf(.8)) * use / 14 ** .5)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
