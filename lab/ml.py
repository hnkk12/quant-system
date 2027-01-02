"""L2, phần dữ liệu: đặc trưng tháng, chuỗi ngày, mục tiêu, cách chia cuốn chiếu và hai phép thử giả.

`python -m lab.ml` ghi .cache/lab_ml/{panel.parquet, chuoi.npz}. Mọi giá cắt trước 24/12/2024.
"""
import sys

import numpy as np
import pandas as pd

from data import io
from data.config import ROOT
from evaluation import methods as m
from features.events_v2 import INSIDER, base_rows
from features.fundamental import fundamental_features
from features.price import price_features

CACHE = ROOT / ".cache" / "lab_ml"
OUT = ROOT / "report" / "lab" / "ml"
PRICE = ["mom_1", "mom_3", "mom_6", "mom_12", "mom_12_1", "vol", "beta", "adv", "ma_ratio"]
EXTRA = ["vol_21", "max_21", "high_52", "illiq", "skew_252"]
RESIDUAL = ["res_mom", "low_idio", "ou_reversal"]
FUNDAMENTAL = ["roe", "gross_margin", "op_margin", "net_margin", "fcf_margin", "ep", "bp", "rev_growth", "accruals",
               "log_market_cap", "margin_up"]
EVENT = [*INSIDER, "sue_eps", "sue_rev", "ann_ret", "days_since_ann"]
STATIC = PRICE + EXTRA + RESIDUAL + FUNDAMENTAL + EVENT
HORIZONS = {1: 21, 3: 63}  # tháng: số phiên
LENGTH = 250
MIN_SECTOR = 5
MIN_COVER = 0.30
VAL_MONTHS = 12
TIM, KIEM = range(2011, 2018), range(2018, 2025)


def centered_rank(s):
    """Hạng trong nhóm, đều trên (-0,5; 0,5); NaN giữ NaN."""
    return (s.rank() - 0.5) / s.notna().sum() - 0.5


def excess(ret, sector):
    """Lãi trừ trung vị ngành cùng ngày; ngành dưới MIN_SECTOR mã thì trừ trung vị cả vũ trụ."""
    g = ret.groupby(sector.fillna("Unknown"))
    return ret - g.transform("median").where(g.transform("count") >= MIN_SECTOR, ret.median())


def forward(adj, filled, last, i, names, h):
    """Lãi từ close phiên i+1 tới close phiên i+1+h. Rời sàn giữa chừng: lấy giá cuối. (lãi, có rời sàn, ngày kết thúc)."""
    j = i + 1 + h
    if j >= len(adj):
        nan = pd.Series(np.nan, names)
        return nan, nan, pd.NaT
    ret = filled.iloc[j][names] / filled.iloc[i + 1][names] - 1
    return ret, (last[names] < j).astype(float), adj.index[j]


def extra_features(r, adj, money, i, names):
    x, now = r[names].iloc[i - 251:i + 1], r[names].iloc[i - 20:i + 1]
    liquid = money[names].iloc[i - 20:i + 1]
    return pd.DataFrame({"vol_21": now.std(), "max_21": now.max(), "high_52": adj[names].iloc[i] / adj[names].iloc[i - 251:i + 1].max(),
                         "illiq": (now.abs() / liquid.where(liquid > 0)).mean(), "skew_252": x.skew()})


def member_mask(index, columns, membership):
    out = np.zeros((len(index), len(columns)), bool)
    where = {s: k for k, s in enumerate(columns)}
    for q in membership.itertuples():
        if q.symbol in where:
            a = index.searchsorted(q.start_date)
            b = len(index) if pd.isna(q.end_date) else index.searchsorted(q.end_date)
            out[a:b, where[q.symbol]] = True
    return out


def rank_among(values, mask):
    """Mỗi ngày: vị trí của từng mã trong phân phối của các THÀNH VIÊN ngày đó, (-0,5; 0,5); thiếu thì 0."""
    out = np.zeros(values.shape, np.float16)
    for t, (v, k) in enumerate(zip(values, mask)):
        ref = np.sort(v[k & np.isfinite(v)])
        ok = np.isfinite(v)
        if len(ref) >= 50:
            out[t, ok] = (np.searchsorted(ref, v[ok]) + np.searchsorted(ref, v[ok], side="right")) / (2 * len(ref)) - 0.5
    return out


def sequences(p, adj, membership):
    """[ngày, mã, 3]: hạng của lãi ngày, biên độ (cao-thấp)/đóng cửa, khối lượng so trung bình 60 phiên trước đó."""
    get = lambda c: p.pivot(index="date", columns="symbol", values=c).to_numpy(float)
    mask = member_mask(adj.index, adj.columns, membership)
    ret = adj.pct_change(fill_method=None).to_numpy()
    span = (get("high") - get("low")) / get("close")
    volume = pd.DataFrame(get("volume"))
    busy = (volume / volume.rolling(60, min_periods=30).mean().shift(1).replace(0, np.nan)).to_numpy()
    return np.stack([rank_among(x, mask) for x in (ret, span, busy)], axis=2)


def raw_panel(p, bench, factors, membership, filed, splits, events, days):
    """Đặc trưng thô + lãi tương lai cho (ngày, thành viên có giá ngày đó)."""
    adj = p.pivot(index="date", columns="symbol", values="adj_close")
    filled, r = adj.ffill(), adj.pct_change(fill_method=None)
    last = pd.Series(len(adj) - 1 - adj.notna().to_numpy()[::-1].argmax(0), adj.columns)
    money = p.assign(v=p["close"] * p["volume"]).pivot(index="date", columns="symbol", values="v")
    rows = base_rows(membership[["symbol", "start_date", "end_date"]], p, days)
    price = price_features(p, bench, days).drop(columns=["rev_1", "above_ma200"])
    f = fundamental_features(filed, p, splits, days)
    margin = f.pivot(index="date", columns="symbol", values="op_margin").reindex(days)
    up = (margin - margin.shift(12)).stack().rename("margin_up").rename_axis(["date", "symbol"]).reset_index()
    out = rows.merge(price, how="left").merge(f.drop(columns=["bad_mcap"]), how="left").merge(up, how="left")
    out = out.merge(events, on=["date", "symbol"], how="left")
    ms = membership.sort_values("start_date")
    parts = []
    for day, g in out.groupby("date"):
        i = adj.index.get_loc(day)
        names = g["symbol"].tolist()
        t = extra_features(r, adj, money, i, names).join(m.residual_signals(r[names], factors, i))
        on = ms[(ms["start_date"] <= day) & (ms["end_date"].isna() | (ms["end_date"] > day))]
        t["sector"] = on.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].reindex(names)
        for k, h in HORIZONS.items():
            t[f"fwd{k}"], t[f"roi{k}"], t[f"end{k}"] = forward(adj, filled, last, i, names, h)
        t["row"], t["col"] = i, adj.columns.get_indexer(names)
        parts.append(g.set_index("symbol").join(t).reset_index())
    return pd.concat(parts, ignore_index=True), adj


def add_labels(d):
    """y1, y3: hạng của lãi vượt trung vị ngành; x_*: đặc trưng thành hạng từng ngày (thiếu = 0)."""
    d = d.copy()
    for k in HORIZONS:
        ex = pd.concat([excess(g[f"fwd{k}"], g["sector"]) for _, g in d.groupby("date")]).reindex(d.index)
        d[f"y{k}"] = ex.groupby(d["date"]).transform(centered_rank)
    return d


def ranked(d):
    return d.groupby("date")[STATIC].transform(centered_rank)


def folds(d, years):
    """[(năm, train, học trong, kiểm định, test)] mặt nạ. Năm Y dự đoán tín hiệu từ 12/(Y-1) tới 11/Y.

    Mẫu học phải có nhãn 3 tháng kết thúc không muộn hơn tín hiệu test đầu; kiểm định là 12 tháng cuối của đoạn học,
    phần học trong phải kết thúc nhãn trước tín hiệu kiểm định đầu."""
    block = (d["date"] + pd.DateOffset(months=1)).dt.year
    # tín hiệu 31/12 + 1 tháng = 31/1; tín hiệu cuối tháng 11 + 1 tháng vẫn trong tháng 12
    for y in years:
        test = block == y
        first = d.loc[test, "date"].min()
        train = (d["end3"] <= first) & d["y3"].notna() & d["y1"].notna()
        val = train & d["date"].isin(np.sort(d.loc[train, "date"].unique())[-VAL_MONTHS:])
        inner = train & (d["end3"] <= d.loc[val, "date"].min())
        yield y, train.to_numpy(), inner.to_numpy(), val.to_numpy(), test.to_numpy()


def hidden_signal(d, seq):
    """Tín hiệu giả định trước: hạng trung bình của lãi ngày 126 phiên gần nhất (mô hình chuỗi và mô hình bảng đều với tới)."""
    total = np.cumsum(seq[:, :, 0].astype(np.float32), axis=0)
    row, col = d["row"].to_numpy(), d["col"].to_numpy()
    return pd.Series(total[row, col] - total[row - 126, col], d.index).groupby(d["date"]).transform(centered_rank)


def fake(d, kind, seed, signal=None, ic=0.03):
    """`xao`: hoán vị lãi giữa các mã trong ngày. `cai`: phát lại đúng các mức lãi đó theo thứ tự ic*tín hiệu + nhiễu."""
    rng, d = np.random.default_rng(seed), d.copy()
    a = 2 * np.sin(np.pi * ic / 6) if kind == "cai" else 0.0  # Spearman -> Pearson của hai biến chuẩn
    for _, at in d.groupby("date").indices.items():
        s = np.zeros(len(at))
        if kind == "cai":
            from scipy.stats import norm
            s = norm.ppf(signal.to_numpy()[at] + 0.5)
        for k in HORIZONS:
            v = d[f"fwd{k}"].to_numpy()[at]
            if np.isnan(v).any():
                continue
            order = np.argsort(np.argsort(a * s + np.sqrt(1 - a * a) * rng.standard_normal(len(at))))
            d.iloc[at, d.columns.get_loc(f"fwd{k}")] = np.sort(v)[order]
    return add_labels(d)


def load():
    d = pd.read_parquet(CACHE / "panel.parquet")
    return d, np.load(CACHE / "chuoi.npz")["x"]


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    p = m.prices(("date", "symbol", "high", "low", "close", "adj_close", "volume"))
    bench = m.table("benchmark")
    bench = bench[bench["date"] < io.holdout_start()]
    filed, membership = m.table("fundamentals"), m.table("membership")
    filed = filed[filed["filed"] < io.holdout_start()]
    calendar = pd.DatetimeIndex(np.sort(p["date"].unique()))
    days = pd.DatetimeIndex([m.last_day(calendar, d) for d in pd.date_range("2006-01-31", "2024-11-30", freq="ME")])
    d, adj = raw_panel(p, bench, m.french(), membership, filed, m.table("splits"), m.table("features_new"), days)
    d = add_labels(d)
    d.to_parquet(CACHE / "panel.parquet", index=False)
    np.savez_compressed(CACHE / "chuoi.npz", x=sequences(p, adj, membership), days=adj.index.to_numpy(), symbols=adj.columns.to_numpy(str))
    g = d.groupby(d["date"].dt.year)
    table = pd.DataFrame({"mau": g.size(), "ma_moi_thang": g.size() / g["date"].nunique(),
                          "roi_san_1t": g["roi1"].sum(), "roi_san_3t": g["roi3"].sum(),
                          **{f"phu_{c}": g[c].apply(lambda s: s.notna().mean()) for c in ("roe", "ep", "sue_eps", "ins_net_mcap_90", "res_mom")}})
    table.to_csv(OUT / "du_lieu.csv", float_format="%.4f")
    print(table.round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
