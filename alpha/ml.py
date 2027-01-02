"""PLAN 6.2: Ridge và LightGBM dự đoán hạng (trong ngành) của lợi nhuận 3 tháng tới, walk-forward.

Khối test năm Y = các tín hiệu từ 12/(Y-1) đến 11/Y. Dữ liệu train chỉ gồm mẫu có nhãn kết thúc trước tín hiệu
đầu khối ít nhất `embargo_months` (và `purge_months`) tháng. Bộ tham số của mỗi năm chọn bằng 12 tháng cuối
của chính tập train đó, không nhìn khối test.
"""
import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from features.price import wide

FEATURES = ["mom_1", "mom_3", "mom_6", "mom_12", "mom_12_1", "rev_1", "vol", "beta", "adv",
            "roe", "gross_margin", "op_margin", "net_margin", "fcf_margin", "ep", "bp", "rev_growth", "accruals"]
LABELS_VI = {"mom_1": "đà 1 tháng", "mom_3": "đà 3 tháng", "mom_6": "đà 6 tháng", "mom_12": "đà 12 tháng",
             "mom_12_1": "đà 12-1 tháng", "rev_1": "đảo chiều 1 tháng", "vol": "biến động", "beta": "beta",
             "adv": "thanh khoản", "roe": "ROE", "gross_margin": "biên gộp", "op_margin": "biên hoạt động",
             "net_margin": "biên ròng", "fcf_margin": "biên dòng tiền tự do", "ep": "lợi nhuận/giá",
             "bp": "sổ sách/giá", "rev_growth": "tăng trưởng doanh thu", "accruals": "lãi không kèm tiền mặt"}
MODELS = ("ridge", "lgbm")
S7 = {"drop": ("adv",), "neutral": "log_market_cap"}  # bỏ thanh khoản, trung hòa quy mô (F0 bổ sung)


def param_grid():
    ridge = [("ridge", {"alpha": a}) for a in (1.0, 10.0, 100.0, 1000.0)]
    trees = [("lgbm", {"num_leaves": n, "learning_rate": r, "min_child_samples": m})
             for n, r, m in itertools.product((7, 15, 31), (0.02, 0.05), (200, 1000))]
    return ridge + trees


def _residual(value, size, date):
    """Bỏ phần giải thích được bằng `size` trong từng ngày, giữ nguyên mức trung bình."""
    x = size.fillna(size.groupby(date).transform("mean")).where(value.notna())
    dx = x - x.groupby(date).transform("mean")
    dy = value - value.groupby(date).transform("mean")
    var = (dx * dx).groupby(date).transform("sum")
    beta = (dx * dy).groupby(date).transform("sum") / var.where(var > 0)
    return value - (beta.fillna(0) * dx).fillna(0)


def make_samples(features, prices, months=3, start=None, drop=(), neutral=None):
    """features (chỉ mã trong vũ trụ): date, symbol, sector, FEATURES. Trả đặc trưng đã đổi thành hạng cắt ngang
    mỗi ngày, `label` (hạng 0..1 trong ngành) và `label_end`."""
    f = features if start is None else features[features["date"] >= pd.Timestamp(start)]
    f = f.sort_values(["date", "symbol"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(f["date"].unique())
    adj = wide(prices, "adj_close")
    # mã hết giá trong kỳ: lấy giá cuối cùng, để tập train không chỉ gồm mã sống sót
    at = adj.ffill().reindex(dates, method="ffill")
    ret = (at.shift(-months) / adj.reindex(dates) - 1).stack().rename("ret").rename_axis(["date", "symbol"])
    end = pd.Series(dates, index=dates).shift(-months)

    out = f[["date", "symbol", "sector"]].copy()
    out[FEATURES] = f.groupby("date")[FEATURES].rank(pct=True)
    value = out[["date", "symbol"]].join(ret, on=["date", "symbol"])["ret"]
    out["label"] = value.groupby([out["date"], out["sector"].fillna("Unknown")]).rank(pct=True)
    out["label_end"] = out["date"].map(end)
    if neutral:
        for column in [*FEATURES, "label"]:
            out[column] = _residual(out[column], f[neutral].astype(float), out["date"])
    if drop:
        out[list(drop)] = np.nan  # cột toàn thiếu: cây không dùng được
    return out


def blocks(samples, min_train_years, gap_months):
    """[(năm, ngày test, mặt nạ train)] cho các năm có đủ `min_train_years` năm mẫu train."""
    year = (samples["date"] + pd.DateOffset(months=1)).dt.year  # tín hiệu tháng 12 thuộc khối năm sau
    first = samples["date"].min()
    out = []
    for y in sorted(year.unique()):
        test = samples.index[year == y]
        cutoff = samples.loc[test, "date"].min() - pd.DateOffset(months=gap_months) + pd.offsets.MonthEnd(0)
        train = samples["label"].notna() & (samples["label_end"] <= cutoff)
        if train.any() and samples.loc[train, "date"].max() >= first + pd.DateOffset(years=min_train_years):
            out.append((int(y), test, train))
    return out


def _matrix(samples, kind):
    x = samples[FEATURES].to_numpy(dtype=float)
    return np.nan_to_num(x - 0.5) if kind == "ridge" else x


def fit(samples, kind, params, seed=42):
    x, y = _matrix(samples, kind), samples["label"].to_numpy() - 0.5
    if kind == "ridge":
        return Ridge(**params).fit(x, y)
    settings = {"objective": "regression", "seed": seed, "deterministic": True, "force_row_wise": True,
                "num_threads": 1, "verbosity": -1, **params}
    return lgb.train(settings, lgb.Dataset(x, y, feature_name=FEATURES), num_boost_round=200)


def predict(model, samples, kind):
    return model.predict(_matrix(samples, kind))


def contributions(model, samples, kind):
    """Đóng góp của từng đặc trưng vào dự đoán (SHAP; cây dùng TreeSHAP có sẵn của LightGBM)."""
    if kind == "ridge":
        x = _matrix(samples, kind)
        values = x * model.coef_
    else:
        values = model.predict(_matrix(samples, kind), pred_contrib=True)[:, :-1]
    return pd.DataFrame(values, columns=FEATURES, index=samples.index)


def reasons(contrib, top=3):
    """Mỗi dòng: tên các đặc trưng kéo điểm lên nhiều nhất."""
    return pd.Series([", ".join(LABELS_VI[c] for c, v in row.nlargest(top).items() if v > 0)
                      for _, row in contrib.iterrows()], index=contrib.index)


def mean_rank_ic(samples, prediction):
    d = pd.DataFrame({"date": samples["date"], "p": prediction, "y": samples["label"]}).dropna()
    ranks = d.groupby("date")[["p", "y"]].rank()
    return float(np.mean([g["p"].corr(g["y"]) for _, g in ranks.groupby(d["date"])]))


def run_block(samples, test, train, val_months, gap_months, grid, seed):
    """Một năm test: với mỗi bộ tham số trả (ic kiểm định, dự đoán test). Không dùng gì ngoài train để chấm."""
    pool = samples[train]
    val_start = pool["date"].max() - pd.DateOffset(months=val_months - 1) - pd.offsets.MonthEnd(1)
    val = pool[pool["date"] > val_start]
    cutoff = val["date"].min() - pd.DateOffset(months=gap_months) + pd.offsets.MonthEnd(0)
    inner = pool[pool["label_end"] <= cutoff]
    out = []
    for kind, params in grid:
        ic = mean_rank_ic(val, predict(fit(inner, kind, params, seed), val, kind))
        out.append((ic, predict(fit(pool, kind, params, seed), samples.loc[test], kind)))
    return out


def walk_forward(features, prices, cfg, grid=None, mapper=None, start=None, drop=(), neutral=None):
    """cfg: strategy.yaml mục ml. Trả dict:

    scores_<ridge|lgbm>: signal_date, symbol, score (bộ tham số chọn theo từng năm);
    trials: {số thứ tự bộ tham số: bảng điểm của riêng bộ đó}; choices: năm, mô hình, bộ tham số, ic kiểm định.
    """
    grid = grid or param_grid()
    if len(grid) > cfg["max_param_sets"]:
        raise ValueError(f"{len(grid)} bộ tham số, tối đa {cfg['max_param_sets']}")
    samples = make_samples(features, prices, cfg["target_months"], start, drop, neutral)
    gap = max(cfg["purge_months"], cfg["embargo_months"])
    folds = blocks(samples, cfg["min_train_years"], gap)
    if not folds:
        raise ValueError("chưa đủ dữ liệu cho năm test nào")
    tasks = [(samples, test, train, 12 * cfg["test_years"], gap, grid, cfg["seed"]) for _, test, train in folds]
    results = mapper(run_block, tasks) if mapper else [run_block(*t) for t in tasks]

    def table(index, values):
        return pd.DataFrame({"signal_date": samples.loc[index, "date"].to_numpy(),
                             "symbol": samples.loc[index, "symbol"].to_numpy(), "score": values})

    trials = {n: pd.concat([table(test, res[n][1]) for (_, test, _), res in zip(folds, results)],
                           ignore_index=True) for n in range(len(grid))}
    out, choices = {"trials": trials, "grid": grid}, []
    for kind in MODELS:
        parts = []
        for (year, test, train), res in zip(folds, results):
            candidates = [n for n, (k, _) in enumerate(grid) if k == kind]
            if not candidates:
                continue
            best = max(candidates, key=lambda n: res[n][0])
            parts.append(table(test, res[best][1]))
            choices.append({"year": year, "model": kind, "set": best, "params": str(grid[best][1]),
                            "val_ic": res[best][0], "train_end": samples.loc[train, "date"].max(),
                            "label_end": samples.loc[train, "label_end"].max(),
                            "test_start": samples.loc[test, "date"].min()})
        if parts:
            out[f"scores_{kind}"] = pd.concat(parts, ignore_index=True)
    out["choices"] = pd.DataFrame(choices)
    return out


def latest_reasons(features, prices, cfg, kind, params, asof=None, start=None):
    """Lý do từng mã tại ngày tín hiệu mới nhất: symbol, score, reasons, và đóng góp từng đặc trưng."""
    samples = make_samples(features, prices, cfg["target_months"], start)
    asof = pd.Timestamp(asof) if asof else samples["date"].max()
    gap = max(cfg["purge_months"], cfg["embargo_months"])
    cutoff = asof - pd.DateOffset(months=gap) + pd.offsets.MonthEnd(0)
    model = fit(samples[samples["label"].notna() & (samples["label_end"] <= cutoff)], kind, params, cfg["seed"])
    now = samples[samples["date"] == asof]
    contrib = contributions(model, now, kind)
    out = pd.DataFrame({"symbol": now["symbol"], "score": predict(model, now, kind), "reasons": reasons(contrib)})
    return pd.concat([out, contrib], axis=1).sort_values("score", ascending=False).reset_index(drop=True)
