"""L4b: bản đồ độ nhạy của lõi 50 (không để chọn ô đẹp nhất). `python -m lab.kiem_thu_do_ben`

grid.csv: mọi tổ hợp số mã x trần x chu kỳ x trễ x phí ở lịch chuẩn (cuối tháng/quý..., lệch 0 phiên).
offset.csv: mọi ngày cân lệch 0-62 phiên của lưới số mã x trần x chu kỳ (trễ 1, phí 10 bps).
"""
import sys

import numpy as np
import pandas as pd

from lab.kiem_thu import OUT, load_panel, schedule, simulate_fast, stats, top_weights

SIZES = [10, 20, 30, 50, 75, 100, 200, None]
CAPS = [None, 0.05, 0.10, 0.15, 0.20]
PERIODS = {"tháng": 1, "quý": 3, "nửa năm": 6, "năm": 12}
LAGS = [0, 1, 5, 21]
BPS = [0, 10, 20, 50]
FIRST = pd.Timestamp("2011-01-03")
CONFIGS = [(n, c) for n in SIZES for c in CAPS]


def label(n):
    return "tất cả" if n is None else n


def main(offsets=range(63)):
    p = load_panel()
    cap = p.cap.astype(np.float64)
    memo = {}

    def weights(row):
        if row not in memo:
            full = np.array([top_weights(cap[row], n, c) for n, c in CONFIGS], dtype=np.float32)
            cols = np.flatnonzero(full.any(0))
            memo[row] = cols, full[:, cols]
        cols, w = memo[row]
        out = np.zeros((len(CONFIGS), cap.shape[1]))
        out[:, cols] = w
        return out / out.sum(1, keepdims=True)

    s = p.dates.get_loc(FIRST)
    dates, rf = p.dates[s:], p.rf[s:]
    spx = stats(p.spx[s:], dates, rf)
    grid, shifted = [], []
    for k in offsets:
        for name, months in PERIODS.items():
            rows = schedule(p.dates, months, k)
            # lần cân cuối cùng trước FIRST trở đi; đủ sớm để trễ 21 phiên vẫn có danh mục
            old = rows[rows + max(LAGS) < s]
            rows = rows[rows >= old[-1]]
            W = np.array([weights(r) for r in rows])
            for lag in LAGS if k == 0 else [1]:
                nav, _, turn, _ = simulate_fast(p, rows, W, BPS, lag, FIRST, detail=True)
                m = stats(nav, dates, rf)
                years = (dates[-1] - dates[0]).days / 365.25
                for i, (n, c) in enumerate(CONFIGS):
                    for j, fee in enumerate(BPS):
                        row = {"so_ma": label(n), "tran": "không" if c is None else c, "chu_ky": name, "tre": lag, "phi_bps": fee,
                               "lech": k, **{x: m[x][i, j] for x in m}, "vong_quay_nam": turn[1:, i].sum() / 2 / years,
                               "tran_kha_thi": c is None or n is None or n * c > 1}
                        if k == 0:
                            grid.append(row)
                        if lag == 1 and fee == 10:
                            shifted.append(row)
    for rows, name in ((grid, "grid"), (shifted, "offset")):
        d = pd.DataFrame(rows)
        d["cagr_hon_sp500"] = d["cagr"] - spx["cagr"]
        d["sharpe_hon_sp500"] = d["sharpe"] - spx["sharpe"]
        d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f", encoding="utf-8")
        print(name, len(d))
    print({k: round(float(v), 4) for k, v in spx.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
