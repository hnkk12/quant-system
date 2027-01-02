"""L2, phần mô hình: Ridge và LightGBM; cuốn chiếu theo năm, mỗi seed một file dự đoán.

`python -m lab.ml_hoc <that|xao|cai> <tim|kiem> <loại+cấu hình,...> [số seed]` ; chạy lại thì bỏ qua phần đã có.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from lab import ml as hs

GRID = {"ridge": {"A": {"alpha": 1000.0}, "B": {"alpha": 100.0}, "C": {"alpha": 10000.0}},
        "lgbm": {"A": {"num_leaves": 15, "learning_rate": 0.02, "min_child_samples": 1000},
                 "B": {"num_leaves": 7, "learning_rate": 0.02, "min_child_samples": 1000},
                 "C": {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 200}}}


def fit(kind, params, x, y, seed, train, test, keep):
    out = []
    x = np.where(keep, x, np.nan)
    for k in range(2):
        if kind == "ridge":
            from sklearn.linear_model import Ridge
            out.append(Ridge(**params).fit(np.nan_to_num(x[train]), y[train, k]).predict(np.nan_to_num(x[test])))
        else:
            import lightgbm as lgb
            settings = {"objective": "regression", "seed": seed, "deterministic": True, "force_row_wise": True, "num_threads": 4,
                        "verbosity": -1, "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1, **params}
            out.append(lgb.train(settings, lgb.Dataset(x[train], y[train, k]), 200).predict(x[test]))
    return np.column_stack(out)


def path(mode, kind, config, seed, year):
    return hs.CACHE / "du_doan" / mode / f"{kind}{config}_{seed}_{year}.parquet"


def run(mode, years, names, seeds, d):
    x, y = hs.ranked(d).to_numpy(np.float32), d[["y1", "y3"]].to_numpy(np.float32)
    for year, train, inner, _, test in hs.folds(d, years):
        # đặc trưng gần như chưa có số ở đoạn học thì trọng số của nó là ngẫu nhiên: bỏ khỏi năm đó
        keep = np.isfinite(x[inner]).mean(0) >= hs.MIN_COVER
        for name in names:
            kind, config = name[:-1], name[-1]
            for seed in range(1 if kind == "ridge" else seeds):
                f = path(mode, kind, config, seed, year)
                if f.exists():
                    continue
                start, pred = time.time(), fit(kind, GRID[kind][config], x, y, seed, train, test, keep)
                f.parent.mkdir(parents=True, exist_ok=True)
                d.loc[test, ["date", "symbol"]].assign(p1=pred[:, 0], p3=pred[:, 1]).to_parquet(f, index=False)
                print(f"{mode} {name} seed{seed} {year}: học {train.sum()}, dt {keep.sum()}, {time.time() - start:.0f}s", flush=True)


def world(mode):
    """Dữ liệu thật, hoặc thế giới giả (`xao3`, `cai3`: lần gieo thứ 3)."""
    d, seq = hs.load()
    if mode != "that":
        kind, seed = mode[:3], int(mode[3:] or 0)
        d = hs.fake(d, kind, 1000 + seed, hs.hidden_signal(d, seq) if kind == "cai" else None)
    return d, seq


def main(mode, window, names, seeds=5):
    locked = json.loads((hs.OUT / "KHOA.json").read_text(encoding="utf-8"))["can_hoc"] if window == "kiem" else None
    names = [n for n in names.split(",") if locked is None or n in locked]
    run(mode, hs.TIM if window == "tim" else hs.KIEM, names, int(seeds), world(mode)[0])


def repeat(names, n, first=1):
    """Gieo lại hai thế giới giả n lần độc lập, mỗi lần 1 seed mô hình: `python -m lab.ml_hoc lap ridgeA,lgbmA 20`."""
    for r in range(int(first), int(first) + int(n)):
        for w in ("xao", "cai"):
            main(f"{w}{r}", "tim", names, 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    repeat(*sys.argv[2:]) if sys.argv[1] == "lap" else main(*sys.argv[1:])
