"""Họ E: một mô hình học chung trên mọi ETF từ xu hướng, biến động, lãi suất, đường cong lợi suất.

Vĩ mô tại ngày t chỉ dùng giá trị có `available < t`. Walk-forward theo năm, cửa sổ mở rộng.
"""
import numpy as np
import pandas as pd

from alpha import ml
from features.price import row_at

MACRO = ["DGS3MO", "DGS10", "T10Y2Y", "BAA10Y", "VIXCLS"]
MIN_TRAIN_YEARS = 5
MODELS = {"ridge10": ("ridge", {"alpha": 10.0}), "ridge100": ("ridge", {"alpha": 100.0}),
          "lgbm7": ("lgbm", {"num_leaves": 7, "learning_rate": 0.02, "min_child_samples": 100}),
          "lgbm15": ("lgbm", {"num_leaves": 15, "learning_rate": 0.02, "min_child_samples": 200})}


def macro_at(macro, dates):
    """Giá trị mới nhất đã công bố trước mỗi ngày và thay đổi so 3 tháng trước đó."""
    out = pd.DataFrame(index=pd.DatetimeIndex(dates))
    for name in MACRO:
        s = macro[macro["series"] == name].dropna(subset=["value"]).sort_values("available")
        available, values = s["available"].to_numpy(), s["value"].to_numpy()

        def last(days):
            i = np.searchsorted(available, days.to_numpy(), side="left") - 1
            return np.where(i >= 0, values[np.clip(i, 0, None)], np.nan) if len(values) else np.full(len(days), np.nan)

        out[name] = last(out.index)
        out[f"{name}_d3"] = out[name] - last(out.index - pd.DateOffset(months=3))
    return out


def samples(panel, macro, dates):
    """date, symbol, đặc trưng, label = lợi suất vượt tiền mặt tới ngày tín hiệu sau / biến động; label_end."""
    dates = pd.DatetimeIndex(dates)
    vol_long, vol_short = panel.vol(120), panel.vol(20)
    ma = panel.prices.rolling(200, min_periods=190).mean()
    m = macro_at(macro, dates)
    frames = []
    for k, date in enumerate(dates):
        i = row_at(panel.prices.index, date)
        vol = vol_long.iloc[i]
        data = {f"mom_{n}": panel.excess(date, pd.DateOffset(months=n)) / vol for n in (1, 3, 6, 12)}
        data["vol"] = vol
        data["vol_ratio"] = vol_short.iloc[i] / vol
        data["ma_ratio"] = (panel.prices.iloc[i] / ma.iloc[i] - 1) / vol
        frame = pd.DataFrame(data).dropna(subset=["mom_12", "vol", "ma_ratio"])
        for column in m.columns:
            frame[column] = m.at[date, column]
        label, end = pd.Series(np.nan, index=frame.index), pd.NaT
        if k + 1 < len(dates):
            end = dates[k + 1]
            j = row_at(panel.prices.index, end)
            future = panel.prices.iloc[j] / panel.prices.iloc[i] - panel.cash.iloc[j] / panel.cash.iloc[i]
            label = (future / (vol / np.sqrt(12))).reindex(frame.index).clip(-4, 4)
        frames.append(frame.assign(label=label, label_end=end, date=date).rename_axis("symbol").reset_index())
    return pd.concat(frames, ignore_index=True)


def predict(table, model, seed=42):
    """Dự đoán ngoài mẫu theo năm: train là mẫu có nhãn kết thúc trước ngày test đầu năm ít nhất 1 tháng."""
    kind, params = MODELS[model]
    columns = [c for c in table.columns if c not in ("symbol", "date", "label", "label_end")]
    first = table["date"].min()
    out = []
    for year, test in table.groupby(table["date"].dt.year):
        start = test["date"].min()
        train = table[table["label"].notna() & (table["label_end"] < start - pd.DateOffset(months=1))]
        if train.empty or train["date"].max() < first + pd.DateOffset(years=MIN_TRAIN_YEARS):
            continue
        x, z, y = train[columns].to_numpy(float), test[columns].to_numpy(float), train["label"].to_numpy(float)
        if kind == "ridge":
            mean, std = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
            std = np.where(std > 0, std, 1.0)
            x, z = np.nan_to_num((x - mean) / std), np.nan_to_num((z - mean) / std)
            score = ml.Ridge(**params).fit(x, y).predict(z)
        else:
            settings = {"objective": "regression", "seed": seed, "deterministic": True, "force_row_wise": True,
                        "num_threads": 1, "verbosity": -1, **params}
            score = ml.lgb.train(settings, ml.lgb.Dataset(x, y), num_boost_round=200).predict(z)
        out.append(test[["date", "symbol"]].assign(score=score, vol=test["vol"]))
    return pd.concat(out, ignore_index=True)


def weights(scores, columns, params):
    """positive: mỗi tài sản 1/N, mua nếu dự đoán dương, cỡ theo 10% / biến động; top_half: nửa điểm cao nhất,
    nghịch đảo biến động."""
    rows = {}
    for date, g in scores.groupby("date"):
        g = g.set_index("symbol")
        if params["sizing"] == "positive":
            w = (g["score"] > 0) * (0.10 / g["vol"]).clip(upper=3.0) / len(g)
            w = w / max(w.sum(), 1.0)
        else:
            top = g.nlargest(max(len(g) // 2, 1), "score")
            w = 1 / top["vol"]
            w /= w.sum()
        rows[date] = w
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns).fillna(0.0)


def grid():
    return [{"model": m, "sizing": s, "universe": u} for u in ("tat_ca", "bo_UUP")
            for m in MODELS for s in ("positive", "top_half")]
