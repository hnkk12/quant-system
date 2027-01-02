"""Thử các phương pháp N1-N6 (đăng ký trước ở docs/nghien_cuu/PHUONG_PHAP_MOI.md). Mọi dữ liệu cắt trước holdout.

python -m evaluation.methods N1 ... ; ghi report/methods_<mã>.csv.
"""
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from alpha import timeseries as ts
from data import fetch, io
from data.config import ROOT, data_dir, load_config
from data.download import parse_french
from evaluation.metrics import performance
from evaluation.statistics import bootstrap_sharpe, log_trials
from features.fundamental import fundamental_features
from portfolio import allocate, core, har

SPLIT = pd.Timestamp("2018-01-01")
WINDOWS = (("tìm", None, SPLIT), ("kiểm", SPLIT, None))
JOBS = 6  # tiến trình con nhẹ (vài chục MB dữ liệu); máy 16 GB RAM
FEE = 0.0010
FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma"]


def table(name):
    return pd.read_parquet(data_dir() / "processed" / "stocks_v2" / f"{name}.parquet")


def prices(columns=("date", "symbol", "close", "adj_close", "volume")):
    p = table("prices")[list(columns)]
    return p[p["date"] < io.holdout_start()]


def french(name="F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", folder="french"):
    with zipfile.ZipFile(fetch.raw_dir() / folder / name) as z:
        f = parse_french(z.read(z.namelist()[0]).decode("latin-1")).set_index("date")
    return f[f.index < io.holdout_start()]


class Members:
    def __init__(self):
        self.m = table("membership")
        self.sectors = self.m.sort_values("start_date").groupby("symbol")["sector"].last()

    def at(self, day):
        m = self.m
        return set(m.loc[(m["start_date"] <= day) & (m["end_date"].isna() | (m["end_date"] > day)), "symbol"])


def parts(index):
    """[(tên đoạn, mặt nạ)] theo ngày tín hiệu."""
    index = pd.DatetimeIndex(index)
    return [(n, np.asarray((index >= a if a is not None else True) & (index < b if b is not None else True)) & np.ones(len(index), bool))
            for n, a, b in WINDOWS]


def liquid(p, members, day, n):
    recent = p[(p["date"] <= day) & (p["date"] > day - pd.Timedelta(days=90))]
    money = (recent["close"] * recent["volume"]).groupby(recent["symbol"]).mean()
    return money[money.index.isin(members.at(day))].nlargest(n).index.tolist()


def last_day(index, day):
    return index[index.searchsorted(day, side="right") - 1]


# ---------- N1 biến động
def _vol_job(name, year, r):
    from arch import arch_model
    r = r.dropna()
    past = r[r.index < f"{year}-01-01"].iloc[-1000:]
    here = r[r.index.year == year]
    if len(past) < 750 or here.empty:
        return []
    models, scale = {}, 100.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind, kw in (("garch", {"vol": "GARCH", "p": 1, "q": 1}), ("egarch", {"vol": "EGARCH", "p": 1, "o": 1, "q": 1})):
            models[kind] = (arch_model(past * scale, mean="Constant", rescale=False, **kw).fit(disp="off").params, kw)
        out = []
        ends = here.groupby(here.index.month).tail(1).index
        close = (1 + r).cumprod()
        for day in ends:
            i = r.index.get_loc(day)
            future = r.iloc[i + 1:i + 23]
            if len(future) < 22:
                continue
            seen = r.iloc[max(0, i - 999):i + 1]
            f = {"roll252": seen.iloc[-252:].var(), "ewma": (seen.iloc[-250:] ** 2).ewm(alpha=0.06).mean().iloc[-1],
                 "har": har.forecast(close.iloc[:i + 1], [day]).iloc[0] ** 2 / 252}
            for kind, (params, kw) in models.items():
                fixed = arch_model(seen * scale, mean="Constant", rescale=False, **kw).fix(params)
                sim = {"method": "simulation", "simulations": 300, "random_state": np.random.RandomState(0)} if kind == "egarch" else {}
                f[kind] = float(fixed.forecast(horizon=22, reindex=False, **sim).variance.to_numpy()[-1].mean()) / scale ** 2
            actual = float((future ** 2).mean())
            for k, v in f.items():
                if v > 0 and actual > 0:
                    out.append((day, name, k, actual / v - np.log(actual / v) - 1))
    return out


def n1():
    p, members = prices(), Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    index = table("benchmark")
    index = index[index["date"] < io.holdout_start()].set_index("date")["adj_close"].pct_change()
    jobs = []
    for year in range(2009, 2025):
        day = last_day(wide.index, pd.Timestamp(f"{year}-01-01"))
        jobs += [(s, year, wide[s]) for s in liquid(p, members, day, 60)] + [("INDEX", year, index)]
    rows = Parallel(n_jobs=JOBS, batch_size=4)(delayed(_vol_job)(*j) for j in jobs)
    d = pd.DataFrame([x for r in rows for x in r], columns=["date", "symbol", "model", "loss"])
    out = []
    for name, mask in parts(d["date"]):
        for scope, inside in (("cổ phiếu", d["symbol"] != "INDEX"), ("chỉ số", d["symbol"] == "INDEX")):
            for k, v in d[mask & inside].groupby("model")["loss"].mean().items():
                out.append({"window": name, "scope": scope, "model": k, "qlike": v})
    return pd.DataFrame(out)


# ---------- N2 hiệp phương sai
def quarter_ends(index, start="2009-12-31"):
    return [last_day(index, q) for q in pd.date_range(start, index[-1] - pd.Timedelta(days=95), freq="QE")]


def n2():
    p, members = prices(), Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    rows = []
    for day in quarter_ends(wide.index):
        i = wide.index.get_loc(day)
        past = wide[liquid(p, members, day, 100)].iloc[i - 251:i + 1]
        past = allocate.fill(past.loc[:, past.notna().sum() >= 200])
        future = wide[past.columns].iloc[i + 2:i + 65].fillna(0)
        for kind in ("sample", "lw", "mp", "pca"):
            w = allocate.min_variance(allocate.covariance(past, kind))
            rows.append((day, kind, float((future @ w).var() * 252)))
    d = pd.DataFrame(rows, columns=["date", "model", "var"])
    return pd.DataFrame([{"window": n, "model": k, "vol": np.sqrt(v)} for n, m in parts(d["date"])
                         for k, v in d[m].groupby("model")["var"].mean().items()])


# ---------- N3 chia vốn trên các mã qua bộ lọc
def growth_history(p, members, days):
    """{ngày: mã qua bộ lọc tăng trưởng D39} tính lại đúng thời điểm."""
    from report import invest
    filed = table("fundamentals")
    filed = filed[filed["filed"] < io.holdout_start()]
    adj = p.pivot(index="date", columns="symbol", values="adj_close")
    close = p.pivot(index="date", columns="symbol", values="close")
    ago = {d: last_day(adj.index, d - pd.DateOffset(years=1)) for d in days}
    f = fundamental_features(filed, p, table("splits"), sorted(set(days) | set(ago.values())))
    f = {d: g.set_index("symbol") for d, g in f.groupby("date")}
    return {d: invest.passing(f[d], f[ago[d]], adj.loc[:d], close.loc[:d], members.at(d), invest.odd_revenue(filed, d))
            for d in days if d in f and ago[d] in f}


def simulate(targets, wide, fee=FEE):
    """{ngày tín hiệu: tỷ trọng} -> lợi suất ngày. Khớp ở close phiên sau, giữ nguyên số cổ phiếu tới kỳ sau, tiền mặt lãi 0."""
    days, out = sorted(targets), []
    held = pd.Series(dtype=float)
    for k, day in enumerate(days):
        a = wide.index.get_loc(day) + 2
        b = wide.index.get_loc(days[k + 1]) + 2 if k + 1 < len(days) else min(a + 63, len(wide))
        w = targets[day]
        names = w.index.union(held.index)
        turnover = (w.reindex(names).fillna(0) - held.reindex(names).fillna(0)).abs().sum()
        grow = (1 + wide[w.index].iloc[a:b].fillna(0)).cumprod()
        value = (grow * w).sum(axis=1) + (1 - w.sum())
        r = value / value.shift(fill_value=1.0) - 1
        r.iloc[0] -= turnover * fee
        out.append(r)
        held = grow.iloc[-1] * w / value.iloc[-1]
    return pd.concat(out)


def score(r, rf=None):
    equity = pd.concat([pd.Series([1.0], [r.index[0] - pd.Timedelta(days=1)]), (1 + r).cumprod()])
    s = performance(equity, 252, rf)
    return {k: s[k] for k in ("sharpe", "cagr", "volatility", "max_drawdown")}


def n3():
    p, members = prices(), Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    rf = french()["rf"]
    days = quarter_ends(wide.index, "2011-03-31")
    chosen = growth_history(p, members, days)
    targets = {m: {} for m in allocate.METHODS}
    for day, names in chosen.items():
        i = wide.index.get_loc(day)
        past = wide[sorted(names)].iloc[i - 251:i + 1]
        past = past.loc[:, past.notna().sum() >= 200]
        for m in targets:
            targets[m][day] = allocate.weights(m, allocate.fill(past)) if past.shape[1] >= 2 else pd.Series(dtype=float)
    bench = table("benchmark").set_index("date")["adj_close"].pct_change()
    curves = {m: simulate(t, wide) for m, t in targets.items()}
    curves["sp500"] = bench.reindex(curves["equal"].index).fillna(0)
    rows = []
    for m, r in curves.items():
        for name, mask in parts(r.index):
            rows.append({"window": name, "model": m, **score(r[mask], rf), **{k: v for k, v in bootstrap_sharpe(
                r[mask], 252, curves["sp500" if m == "equal" else "equal"][mask]).items() if k.startswith("diff")}})
    pd.DataFrame(curves).to_csv(ROOT / "report" / "methods_N3_curves.csv", float_format="%.6f")
    return pd.DataFrame(rows)


# ---------- N4 tín hiệu cắt ngang
def residual_signals(r, factors, i):
    """r: lợi suất [ngày, mã] tới dòng i. Đà tăng phần dư FF5, biến động riêng, s-score OU trên phần dư PCA."""
    x = r.iloc[i - 251:i + 1]
    x = x.loc[:, x.notna().sum() >= 230].fillna(0)
    f = factors.reindex(x.index).fillna(0)
    y = x.to_numpy() - f["rf"].to_numpy()[:, None]
    a = np.column_stack([np.ones(len(f)), f[FACTORS].to_numpy()])
    residual = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    noise = residual.std(0)
    noise[noise == 0] = np.nan
    # mô hình hồi quy có hằng số nên tổng phần dư cả cửa sổ bằng 0: đà tăng bỏ hằng số ra khỏi phần giải thích
    alpha = np.linalg.lstsq(a, y, rcond=None)[0][0]
    out = pd.DataFrame({"res_mom": (residual[:-21] + alpha).sum(0) / (noise * np.sqrt(231)), "low_idio": -noise}, index=x.columns)
    z = (x - x.mean()) / x.std().replace(0, np.nan)
    z = z.fillna(0).to_numpy()
    u = np.linalg.svd(z, full_matrices=False)[0][:, :15]
    tail = np.column_stack([np.ones(60), u[-60:]])
    path = (x.to_numpy()[-60:] - tail @ np.linalg.lstsq(tail, x.to_numpy()[-60:], rcond=None)[0]).cumsum(0)
    life, s = ts.ou(path)
    out["ou_reversal"] = np.where(life < 30, -s, np.nan)
    return out


def newey(x, lag):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    e, n = x - x.mean(), len(x)
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    return x.mean(), x.mean() / np.sqrt(v / n)


SIGNALS = ["res_mom", "ou_reversal", "kalman", "low_idio", "sue_eps", "rev_growth", "margin_up"]


def panel():
    p, members, factors = prices(), Members(), french()
    adj = p.pivot(index="date", columns="symbol", values="adj_close")
    r = adj.pct_change(fill_method=None)
    logp = np.log(adj.ffill())
    days = [last_day(adj.index, d) for d in pd.date_range("2010-12-31", "2024-11-30", freq="ME")]
    filed = table("fundamentals")
    f = fundamental_features(filed[filed["filed"] < io.holdout_start()], p, table("splits"),
                             sorted({last_day(adj.index, d) for d in pd.date_range("2009-12-31", "2024-11-30", freq="ME")}))
    f = f.set_index(["date", "symbol"])[["rev_growth", "op_margin"]]
    margin = f["op_margin"].unstack()
    f["margin_up"] = (margin - margin.shift(12)).stack()
    sue = table("features_new").set_index(["date", "symbol"])["sue_eps"]
    frames = []
    for day in days:
        i = adj.index.get_loc(day)
        names = sorted(members.at(day) & set(adj.columns[adj.iloc[i].notna()]))
        t = residual_signals(r[names], factors, i)
        window = logp[names].iloc[i - 503:i + 1]
        window = window.loc[:, window.notna().all()]
        t["kalman"] = pd.Series(ts.kalman_trend(window), window.columns) / r[window.columns].iloc[i - 251:i + 1].std()
        t["rev_growth"], t["margin_up"] = f["rev_growth"].get(day), f["margin_up"].get(day)
        t["sue_eps"] = sue.get(day)
        for h, k in (("fwd1", 21), ("fwd3", 63)):
            t[h] = adj.ffill().iloc[i + 1 + k][t.index] / adj.iloc[i + 1][t.index] - 1 if i + 1 + k < len(adj) else np.nan
        frames.append(t.rename_axis("symbol").reset_index().assign(date=day))
    return pd.concat(frames, ignore_index=True)


def n4():
    from sklearn.linear_model import ElasticNetCV
    from sklearn.model_selection import TimeSeriesSplit
    d = panel()
    ranks = d.groupby("date")[SIGNALS].rank(pct=True).sub(0.5).fillna(0)
    target = d.groupby("date")["fwd3"].rank(pct=True) - 0.5
    learn = (d["date"] < SPLIT - pd.DateOffset(months=4)) & target.notna()
    model = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9], cv=TimeSeriesSplit(5), random_state=0).fit(ranks[learn], target[learn])
    d["elastic"] = model.predict(ranks) if np.abs(model.coef_).sum() > 0 else np.nan
    rows = []
    for s in [*SIGNALS, "elastic"]:
        h = "fwd1" if s == "ou_reversal" else "fwd3"
        ic = d.dropna(subset=[s, h]).groupby("date")[[s, h]].apply(lambda g: g[s].corr(g[h], method="spearman"))
        for name, mask in parts(ic.index):
            if s == "elastic" and name == "tìm":
                continue
            mean, t = newey(ic[mask], 1 if h == "fwd1" else 3) if mask.sum() > 12 else (np.nan, np.nan)
            rows.append({"window": name, "model": s, "ic": mean, "t": t, "months": int(mask.sum())})
    out = pd.DataFrame(rows)
    out["coef"] = out["model"].map(dict(zip(SIGNALS, model.coef_)))
    return out


# ---------- N5 cặp cùng ngành
def _pairs_job(day, stop, logp, sectors):
    i = logp.index.get_loc(day)
    learn = logp.iloc[i - 251:i + 1].dropna(axis=1)
    found = ts.find_pairs(learn, sectors)
    trade = logp.iloc[i + 1:stop]
    out = {"static": np.zeros(len(trade)), "kalman": np.zeros(len(trade))}
    for q in found.itertuples():
        y, x = trade[q.a].ffill().to_numpy(), trade[q.b].ffill().to_numpy()
        ry, rx = np.diff(y, prepend=learn[q.a].iloc[-1]), np.diff(x, prepend=learn[q.b].iloc[-1])
        full_y, full_x = np.concatenate([learn[q.a], y]), np.concatenate([learn[q.b], x])
        # ước lượng nhiễu đo từ đoạn học; z của Kalman là sai số dự báo chuẩn hóa
        beta_k, z_k = ts.kalman_hedge(full_y, full_x, start=(np.array([q.alpha, q.beta]), q.sd ** 2))
        for kind, beta, z in (("static", np.full(len(y), q.beta), (y - q.alpha - q.beta * x) / q.sd),
                              ("kalman", beta_k[len(learn):], z_k[len(learn):])):
            side = ts.band(np.nan_to_num(z))
            wy, wx = side / (1 + np.abs(beta)), -side * beta / (1 + np.abs(beta))
            # vị thế quyết ở close t, khớp close t+1, hưởng lãi từ t+2
            py, px = np.concatenate([[0, 0], wy[:-2]]), np.concatenate([[0, 0], wx[:-2]])
            cost = (np.abs(np.diff(py, prepend=0)) + np.abs(np.diff(px, prepend=0))) * FEE
            out[kind] += np.nan_to_num(py * np.expm1(ry) + px * np.expm1(rx) - cost) / 20
    return trade.index, out, len(found)


def n5():
    p, members = prices(), Members()
    logp = np.log(p.pivot(index="date", columns="symbol", values="adj_close"))
    marks = list(range(logp.index.get_loc(last_day(logp.index, pd.Timestamp("2010-12-31"))), len(logp) - 21, 126))
    jobs = []
    for i in marks:
        names = liquid(p, members, logp.index[i], 100)
        jobs.append((logp.index[i], min(i + 127, len(logp)), logp[names], members.sectors.to_dict()))
    done = Parallel(n_jobs=JOBS)(delayed(_pairs_job)(*j) for j in jobs)
    rows = []
    for kind in ("static", "kalman"):
        r = pd.concat([pd.Series(o[kind], idx) for idx, o, _ in done])
        for name, mask in parts(r.index):
            b = bootstrap_sharpe(r[mask], 252)
            rows.append({"window": name, "model": kind, **score(r[mask]), "low": b["low"], "high": b["high"],
                         "pairs": np.mean([n for _, _, n in done])})
    return pd.DataFrame(rows)


# ---------- N6 trạng thái thị trường
def _fit_year(r, year):
    return year, ts.markov_fit(r[r.index.year < year].iloc[-1560:].to_numpy())


def n6():
    f = french("F-F_Research_Data_Factors_daily_CSV.zip", "french_v2")
    daily = (f["mkt_rf"] + f["rf"]).dropna()
    level = (1 + daily).cumprod()
    weekly = level.resample("W-FRI").last().ffill()
    r = weekly.pct_change().dropna()
    years = range(1946, 2025)
    params = dict(Parallel(n_jobs=JOBS)(delayed(_fit_year)(r, y) for y in years))
    calm = pd.concat([pd.Series(ts.markov_filter(r[r.index.year <= y].iloc[-1560:].to_numpy(), params[y]),
                                r[r.index.year <= y].index[-1560:]).loc[str(y)] for y in years])
    above = (level > level.rolling(200).mean()).reindex(calm.index, method="ffill")
    signal = {"markov": (calm > 0.5).astype(float), "ma200": above.astype(float), "hold": calm * 0 + 1}
    rows = []
    for k, s in signal.items():
        # quyết cuối tuần, khớp close phiên kế, hưởng lãi từ phiên sau nữa
        w = s.reindex(daily.index.union(s.index)).ffill().reindex(daily.index).shift(2).loc["1946-02":]
        x = w * daily + (1 - w) * f["rf"] - w.diff().abs().fillna(0) * FEE
        x = x.dropna()
        for name, a, b in (("1946-1999", "1946", "1999"), ("2000-2024", "2000", "2024")):
            rows.append({"window": name, "model": k, **score(x[a:b], f["rf"]), "invested": float(w[a:b].mean()),
                         "switches": float(w[a:b].diff().abs().sum() / (int(b) - int(a) + 1))})
    return pd.DataFrame(rows)


# ---------- N7 danh mục toàn cổ phiếu
GROWTH_SHARE = 0.30


def n7():
    p, members = prices(), Members()
    wide = p.pivot(index="date", columns="symbol", values="adj_close").pct_change(fill_method=None)
    days = quarter_ends(wide.index, "2011-03-31")
    chosen = growth_history(p, members, days)
    who = table("issuers").drop_duplicates("symbol").set_index("symbol")["cik"].to_dict()
    caps = table("mcap").dropna(subset=["market_cap"])
    caps = {d: g.set_index("symbol")["market_cap"] for d, g in caps[caps["date"] < io.holdout_start()].groupby("date")}
    stamps = pd.DatetimeIndex(sorted(caps))
    targets = {k: {} for k in "abcd"}
    for d in days:
        c = caps[last_day(stamps, d)]
        base = core.weights(core.one_per_company(c[c.index.isin(members.at(d) & set(wide.columns))], who))
        names = chosen.get(d, [])
        a = allocate.cap(pd.Series(1.0, names), 0.10) if names else pd.Series(dtype=float)
        targets["a"][d], targets["b"][d] = a, core.blend(base, names, 1.0)
        targets["c"][d], targets["d"][d] = base, core.blend(base, names, GROWTH_SHARE)
    rf = french()["rf"]
    curves = {k: simulate(t, wide) for k, t in targets.items()}
    curves["sp500"] = table("benchmark").set_index("date")["adj_close"].pct_change().reindex(curves["c"].index).fillna(0)
    rows = []
    for k, r in curves.items():
        for name, mask in [*parts(r.index), ("cả hai", np.ones(len(r), bool))]:
            diff = bootstrap_sharpe(r[mask], 252, curves["sp500"][mask]) if k != "sp500" else {}
            rows.append({"window": name, "model": k, **score(r[mask], rf), **{x: v for x, v in diff.items() if x.startswith("diff")}})
    pd.DataFrame(curves).to_csv(ROOT / "report" / "methods_N7_curves.csv", float_format="%.6f")
    return pd.DataFrame(rows)


STUDIES = {"N7": n7, "N1": n1, "N2": n2, "N3": n3, "N4": n4, "N5": n5, "N6": n6}


def run(name):
    out = STUDIES[name]()
    out.to_csv(ROOT / "report" / f"methods_{name}.csv", index=False, float_format="%.6f")
    benches = {"N1": ["roll252"], "N2": ["sample"], "N3": ["equal", "sp500"], "N6": ["hold"], "N7": ["sp500"]}.get(name, [])
    last = out[~out["model"].isin(benches)].drop_duplicates("model", keep="last")
    log_trials(ROOT / "experiments.csv", [{"stage": "N", "market": "methods", "name": f"{name}-{r['model']}", "config": "dang-ky",
                                           **{k: r.get(k, np.nan) for k in ("sharpe", "cagr", "max_drawdown")}}
                                          for r in last.to_dict("records")])
    print(out.round(4).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for study in sys.argv[1:]:
        run(study)
