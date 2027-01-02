"""Vòng V2 (docs/nghien_cuu/PHUONG_AN_V2.md): Ridge, LightGBM và trung bình hạng của hai mô hình,
đặc trưng cũ + mới, nhãn một hoặc nhiều kỳ. Walk-forward, chia khối và lưới tham số như alpha/ml.py.
"""
import numpy as np
import pandas as pd

from alpha import ml
from alpha.analysis import newey_west_t
from features.price import wide

GROUPS = {"noi_bo": ["ins_buyers_90", "ins_buyers_180", "ins_sellers_90", "ins_sellers_180", "ins_net_mcap_90",
                     "ins_net_mcap_180", "ins_officer_buy_90", "ins_officer_buy_180"],
          "bat_ngo_loi_nhuan": ["sue_eps", "sue_rev"],
          "phan_ung_cong_bo": ["ann_ret", "days_since_ann"],
          "ban_khong": ["short_ratio", "short_ratio_chg"]}
HORIZONS = {"V1": (3,), "V2": (3,), "V3": (1, 3, 6)}
MIN_NAMES = 5


def make_samples(features, prices, columns, horizons=(3,), start=None):
    """Đặc trưng thành hạng cắt ngang mỗi ngày; `label` = trung bình hạng (trong ngành) của lợi nhuận các kỳ
    `horizons` tháng, thiếu một kỳ thì NaN; `label_end` = ngày kết thúc kỳ dài nhất."""
    f = features if start is None else features[features["date"] >= pd.Timestamp(start)]
    f = f.sort_values(["date", "symbol"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(f["date"].unique())
    adj = wide(prices, "adj_close")
    at = adj.ffill().reindex(dates, method="ffill")  # mã hết giá trong kỳ lấy giá cuối
    out = f[["date", "symbol", "sector"]].copy()
    out[columns] = f.groupby("date")[columns].rank(pct=True)
    sector = out["sector"].fillna("Unknown")
    labels = []
    for months in horizons:
        ret = (at.shift(-months) / adj.reindex(dates) - 1).stack().rename("ret").rename_axis(["date", "symbol"])
        value = out[["date", "symbol"]].join(ret, on=["date", "symbol"])["ret"]
        labels.append(value.groupby([out["date"], sector]).rank(pct=True))
    out["label"] = pd.concat(labels, axis=1).mean(axis=1, skipna=False)
    out["label_end"] = out["date"].map(pd.Series(dates, index=dates).shift(-max(horizons)))
    return out


def _matrix(samples, columns, kind):
    x = samples[columns].to_numpy(dtype=float)
    return np.nan_to_num(x - 0.5) if kind == "ridge" else x


def _fit_predict(train, test, columns, kind, params, seed):
    x, y = _matrix(train, columns, kind), train["label"].to_numpy() - 0.5
    if kind == "ridge":
        model = ml.Ridge(**params).fit(x, y)
    else:
        settings = {"objective": "regression", "seed": seed, "deterministic": True, "force_row_wise": True,
                    "num_threads": 1, "verbosity": -1, **params}
        model = ml.lgb.train(settings, ml.lgb.Dataset(x, y, feature_name=list(columns)), num_boost_round=200)
    return model.predict(_matrix(test, columns, kind))


def run_block(samples, test, train, columns, val_months, gap, grid, seed):
    """Một năm test: mỗi bộ tham số trả (IC kiểm định, dự đoán test). Chỉ chấm trong train."""
    pool = samples[train]
    val_start = pool["date"].max() - pd.DateOffset(months=val_months - 1) - pd.offsets.MonthEnd(1)
    val = pool[pool["date"] > val_start]
    cutoff = val["date"].min() - pd.DateOffset(months=gap) + pd.offsets.MonthEnd(0)
    inner = pool[pool["label_end"] <= cutoff]
    return [(ml.mean_rank_ic(val, _fit_predict(inner, val, columns, kind, params, seed)),
             _fit_predict(pool, samples.loc[test], columns, kind, params, seed)) for kind, params in grid]


def gap_months(cfg, horizons):
    return max(cfg["purge_months"], cfg["embargo_months"], max(horizons))


def walk_forward(features, prices, cfg, columns, horizons=(3,), grid=None, mapper=None, start=None):
    """Trả dict: samples; scores (ridge, lgbm, mean: signal_date, symbol, score); trials {số bộ: bảng điểm};
    grid; choices (năm, mô hình, bộ tham số, IC kiểm định, mốc train/test)."""
    grid = grid or ml.param_grid()
    if len(grid) > cfg["max_param_sets"]:
        raise ValueError(f"{len(grid)} bộ tham số, tối đa {cfg['max_param_sets']}")
    samples = make_samples(features, prices, columns, horizons, start)
    gap = gap_months(cfg, horizons)
    folds = ml.blocks(samples, cfg["min_train_years"], gap)
    if not folds:
        raise ValueError("chưa đủ dữ liệu cho năm test nào")
    tasks = [(samples, test, train, columns, 12 * cfg["test_years"], gap, grid, cfg["seed"])
             for _, test, train in folds]
    results = mapper(run_block, tasks) if mapper else [run_block(*t) for t in tasks]

    def table(index, values):
        return pd.DataFrame({"signal_date": samples.loc[index, "date"].to_numpy(),
                             "symbol": samples.loc[index, "symbol"].to_numpy(), "score": values})

    trials = {n: pd.concat([table(test, res[n][1]) for (_, test, _), res in zip(folds, results)],
                           ignore_index=True) for n in range(len(grid))}
    scores, choices = {}, []
    for kind in ml.MODELS:
        candidates = [n for n, (k, _) in enumerate(grid) if k == kind]
        if not candidates:
            continue
        parts = []
        for (year, test, train), res in zip(folds, results):
            best = max(candidates, key=lambda n: res[n][0])
            parts.append(table(test, res[best][1]))
            choices.append({"year": year, "model": kind, "set": best, "params": str(grid[best][1]),
                            "val_ic": res[best][0], "label_end": samples.loc[train, "label_end"].max(),
                            "test_start": samples.loc[test, "date"].min()})
        scores[kind] = pd.concat(parts, ignore_index=True)
    if len(scores) == 2:
        scores["mean"] = mean_rank(scores["ridge"], scores["lgbm"])
    return {"samples": samples, "scores": scores, "trials": trials, "grid": grid,
            "choices": pd.DataFrame(choices)}


def mean_rank(a, b):
    """Trung bình hạng (0..1, theo từng ngày) của hai bảng điểm."""
    m = a.merge(b, on=["signal_date", "symbol"], suffixes=("_a", "_b"))
    ranks = m.groupby("signal_date")[["score_a", "score_b"]].rank(pct=True)
    return m[["signal_date", "symbol"]].assign(score=ranks.mean(axis=1))


def monthly_ic(samples, scores, column="label"):
    """Rank IC mỗi tháng giữa điểm và `column` của samples."""
    d = scores.merge(samples[["date", "symbol", column]], left_on=["signal_date", "symbol"],
                     right_on=["date", "symbol"]).dropna(subset=["score", column])
    out = {}
    for date, g in d.groupby("signal_date"):
        if len(g) >= MIN_NAMES and g["score"].nunique() > 1 and g[column].nunique() > 1:
            out[date] = g["score"].rank().corr(g[column].rank())
    return pd.Series(out, dtype=float)


def ic_stats(series, horizons):
    """(IC trung bình, t Newey-West với trễ = kỳ dài nhất - 1, số tháng)."""
    return (float(series.mean()) if len(series) else np.nan, newey_west_t(series, max(horizons) - 1),
            len(series))


def feature_ic(samples, dates, columns, horizons=(3,)):
    """IC hạng của từng đặc trưng mới trên các tháng test, kèm tỷ lệ mã có số liệu."""
    part = samples[samples["date"].isin(dates)]
    group = {c: g for g, cs in GROUPS.items() for c in cs}
    rows = []
    for c in columns:
        scores = part[["date", "symbol", c]].rename(columns={"date": "signal_date", c: "score"})
        mean, t, n = ic_stats(monthly_ic(part, scores), horizons)
        rows.append({"nhom": group.get(c, "khac"), "dac_trung": c, "ic": mean, "t": t, "thang": n,
                     "do_phu": float(part[c].notna().mean())})
    return pd.DataFrame(rows)
