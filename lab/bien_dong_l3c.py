"""L3c: giảm cổ phiếu khi dự báo biến động cao. python -m lab.bien_dong_l3c

Chốt trước khi chạy: tỷ trọng = min(1, mục tiêu / dự báo), mục tiêu 15% và 20%/năm, không đòn bẩy, phần còn lại lãi tín phiếu.
Quyết ở close cuối tháng t, khớp close t+1, hưởng lãi từ t+2; phí 10 bps trên phần đổi (báo thêm 20 bps, trễ 5 phiên, quyết mỗi ngày).
Hai sân: thị trường Mỹ (French) từ 1930, dự báo không cần VIX; S&P 500 (VFINX rồi SPY) từ 1990, thêm dự báo có VIX (từ 1993 vì cần 750 mẫu)
và bản đề cử L3a (đăng ký ghi từ 2008 vì chờ họ học máy; bản được chọn là hồi quy nên chạy được từ 2005). So với giữ 100% và với tỷ trọng CỐ ĐỊNH bằng trung bình của chính bản đó (tách phần do canh thời điểm).
Không chọn bản nào ở đây: mọi bản đều báo.
"""
import json
import sys

import numpy as np
import pandas as pd

from data import io
from data.config import data_dir
from evaluation import methods as M
from evaluation.statistics import bootstrap_sharpe
from lab import bien_dong_l3a as L
from lab.bien_dong_l3b import market

TARGETS = (0.15, 0.20)
PERIODS = {"french": [("1930-1962", "1930", "1962"), ("1963-1989", "1963", "1989"), ("1990-2004", "1990", "2004"), ("2005-2017", "2005", "2017"),
                      ("2018-2024", "2018", "2024"), ("cả kỳ", "1930", "2024")],
           "sp500": [("1990-2004", "1990", "2004"), ("2005-2017", "2005", "2017"), ("2018-2024", "2018", "2024"), ("cả kỳ", "1990", "2024")]}


def run_rule(forecast, r, rf, target, fee=0.0010, delay=2, daily=False):
    """forecast: biến động NĂM dự báo theo ngày quyết -> (lãi ngày, tỷ trọng). delay=2: quyết t, lãi từ t+2."""
    w = (target / forecast.reindex(r.index)).clip(upper=1.0)
    if not daily:
        month = pd.Series(r.index.to_period("M"), r.index)
        w = w.where(month != month.shift(-1)).iloc[:-1].reindex(r.index)  # ngày cuối bảng chưa chắc là cuối tháng
        w = w.ffill()
    w = w.shift(delay)
    first = w.first_valid_index()
    w, x, cash = w[first:], r[first:], rf.reindex(r.index).ffill()[first:]
    # tỷ trọng quyết giữ nguyên trong kỳ (cân lại mỗi ngày); phí chỉ tính trên phần đổi tỷ trọng
    return w * x + (1 - w) * cash - w.diff().abs().fillna(0) * fee, w


def sp500():
    p = pd.read_parquet(data_dir() / "processed" / "multi" / "prices.parquet", columns=["date", "symbol", "adj_close"], filters=[("symbol", "==", "SPY")])
    return p[p["date"] < io.holdout_start()].set_index("date")["adj_close"].sort_index().pct_change().dropna()


def linear(r, name, v):
    x = pd.DataFrame({"r": r, "g": r ** 2})
    f = L.features(x, v, x, True)
    return np.sqrt(L.clip(L.regress(f, L.LINEAR[name][2], L.LINEAR[name][1]), f["target"]) * 252)


def main():
    v, rf = L.vix(), M.french("F-F_Research_Data_Factors_daily_CSV.zip", "french_v2")["rf"]
    fr, sp = market(), sp500()
    best = json.loads((L.OUT / "khoa_l3a.json").read_text(encoding="utf-8"))["de_cu"]
    pred = pd.concat([L.load([best], p) for p in ("tim", "kiem")]).loc["spy"].droplevel("symbol")[best].sort_index()
    pred = pred[~pred.index.duplicated()]
    # các ngày cuối 2017 có kỳ đích vắt qua 2018 không nằm trong đoạn nào: giữ dự báo gần nhất
    pred = np.sqrt(pred * 252).reindex(sp.index[(sp.index >= pred.index[0])]).ffill()
    cases = [("french", n, fr, linear(fr, n, v)) for n in ("har", "loghar_r", "lev_log")]
    cases += [("sp500", n, sp, linear(sp, n, v)) for n in ("har", "loghar_r", "lev_log", "vix_log")] + [("sp500", f"de_cu:{best}", sp, pred)]
    rows, trials, curves = [], [], {}
    for field, name, r, forecast in cases:
        for target in TARGETS:
            runs = {"chinh": {}, "phi20": {"fee": 0.0020}, "tre5": {"delay": 6}, "moi_ngay": {"daily": True}}
            for variant, kw in runs.items():
                x, w = run_rule(forecast, r, rf, target, **kw)
                start = PERIODS[field][-1][1]
                x, w = x[start:], w[start:]
                hold, cash = r.reindex(x.index), rf.reindex(x.index).ffill().fillna(0)
                if variant == "chinh":
                    curves[f"{field}|{name}|{target:.0%}"] = x
                    curves.setdefault(f"{field}|giu", r[start:])
                for period, a, b in PERIODS[field]:
                    z, h, c, k = x[a:b], hold[a:b], cash[a:b], w[a:b]
                    if len(z) < 1000 or (variant != "chinh" and period != "cả kỳ"):
                        continue
                    fixed = k.mean() * h + (1 - k.mean()) * c
                    row = {"san": field, "du_bao": name, "muc_tieu": target, "ban": variant, "doan": period, "tu": z.index[0].date(), "den": z.index[-1].date()}
                    for tag, y in (("", z), ("giu_", h), ("codinh_", fixed)):
                        row |= {tag + key: val for key, val in M.score(y, c).items()}
                    test = bootstrap_sharpe(z - c, 252, h - c)
                    row |= {"chenh_sharpe": test["diff"], "thap": test["diff_low"], "cao": test["diff_high"], "p": test["p_diff_le_0"],
                            "ti_trong_tb": k.mean(), "doi_moi_nam": k.diff().abs().sum() / (len(k) / 252)}
                    rows.append(row)
                    trials.append({"name": f"L3c-{field}-{name}-{target:.0%}-{variant}", "config": f"muc tieu {target:.0%}", "window": period,
                                   "sharpe": row["sharpe"], "cagr": row["cagr"], "max_drawdown": row["max_drawdown"], "ghi_chu": f"giu nguyen: Sharpe {row['giu_sharpe']:.3f}"})
    out = pd.DataFrame(rows)
    out.to_csv(L.OUT / "l3c.csv", index=False, float_format="%.5f")
    pd.DataFrame(trials).to_csv(L.TMP / "trials_l3c.csv", index=False)
    for field in PERIODS:
        c = pd.DataFrame({k.split("|", 1)[1]: s for k, s in curves.items() if k.startswith(field)}).rename_axis("date")
        c.to_csv(L.OUT / f"l3c_lai_ngay_{field}.csv", float_format="%.6f")
        month = pd.DataFrame({k: (1 + s.dropna()).groupby(s.dropna().index.to_period("M")).prod() - 1 for k, s in c.items()})
        month.rename_axis("thang").to_csv(L.OUT / f"l3c_lai_thang_{field}.csv", float_format="%.6f")
    show = ["san", "du_bao", "muc_tieu", "ban", "doan", "sharpe", "giu_sharpe", "codinh_sharpe", "cagr", "giu_cagr", "codinh_cagr", "max_drawdown",
            "giu_max_drawdown", "codinh_max_drawdown", "chenh_sharpe", "thap", "cao", "ti_trong_tb", "doi_moi_nam"]
    print(out[show].round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
