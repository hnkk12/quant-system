"""L1c: chọn nhân tố nào chạy tháng sau, trên danh mục long-short của Open Source Asset Pricing (bản 10/2026).

    python -m lab.lich_su_ml tim | gia | kiem

Bảng chính: PredictorAltPorts_LiqScreen_VWforce (theo cách của bài gốc nhưng ép cân theo vốn hóa).
Hai vũ trụ: `cong_bo` chỉ dùng nhân tố có năm công bố < năm dự báo (cả khi học lẫn khi chọn); `tat_ca` dùng mọi nhân tố
nên NHÌN TRƯỚC (năm 1980 chưa ai biết các nhân tố này), chỉ để đối chiếu.
Quyết định cuối tháng t, ăn lãi tháng t+1; học lại mỗi tháng 1, chỉ với mục tiêu đã xong trước 31/12.
Luật chọn (viết trước khi chạy): mỗi họ lấy cấu hình có Sharpe sau phí của nhóm 1/3 điểm cao nhất lớn nhất trong TÌM, vũ trụ `cong_bo`.
"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import fetch
from evaluation.statistics import bootstrap_sharpe
from lab.lich_su import END, OUT, RAW, curves, holm, log, newey_west, stats, write

URL = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10/"
FILES = {"VWforce": "Portfolios/Full%20Sets%20Alt/PredictorAltPorts_LiqScreen_VWforce.parquet",
         "ME20": "Portfolios/Full%20Sets%20Alt/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"}
WINDOWS = {"tim": ("1975-01", "1999-12"), "kiem": ("2000-01", "2024-11")}
CONFIGS = {"momentum": {"dt_1": ("r1",), "dt_12": ("r12",)},
           "ridge": {"ridge_100": 1e2, "ridge_10000": 1e4},
           "mlp": {"mlp_16": (16,), "mlp_32_16": (32, 16)}}
SEEDS, MIN_FACTORS, LEG_BPS = 5, 10, 10
FEATURES = ["r1", "r3", "r6", "r12", "r36", "r60", "history", "vol_rank", "all_r12"]


def load(kind="VWforce"):
    """(lãi tháng thập phân [tháng, nhân tố] tới 11/2024, năm công bố)."""
    x = pd.read_parquet(fetch.fetch(f"{RAW}/osap_{kind}.parquet", URL + FILES[kind]), columns=["signalname", "port", "date", "ret"])
    x = x[x["port"] == "LS"]
    x["month"] = pd.PeriodIndex(pd.to_datetime(x["date"]), freq="M")
    r = x.pivot(index="month", columns="signalname", values="ret").sort_index() / 100
    doc = pd.read_csv(fetch.fetch(f"{RAW}/SignalDoc.csv", URL + "SignalDoc.csv"), usecols=["Acronym", "Year"]).set_index("Acronym")["Year"]
    r = r.reindex(pd.period_range(r.index[0], END, freq="M"))
    return r, doc.reindex(r.columns).astype(float)


def panel(r):
    """Mỗi dòng (t, nhân tố): đặc trưng biết tại cuối tháng t, và y = lãi tháng t+1 chia biến động tại t."""
    vol = r.rolling(36, min_periods=24).std()
    f = {f"r{k}": r.rolling(k, min_periods=max(1, int(k * .8))).mean() / vol * np.sqrt(k) for k in (1, 3, 6, 12, 36, 60)}
    f["history"] = r.expanding(36).mean() / r.expanding(36).std() * np.sqrt(12)
    f["vol_rank"] = vol.rank(axis=1, pct=True) - 0.5
    f["all_r12"] = f["r12"].mul(0).add(f["r12"].mean(axis=1), axis=0)
    f["vol"], f["next"] = vol, r.shift(-1)
    out = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
    out.index.names = ["t", "factor"]
    out = out[r.stack(future_stack=True).notna().to_numpy()].dropna(subset=[*FEATURES, "vol"])
    out["y"] = (out["next"] / out["vol"]).clip(-5, 5)
    out[FEATURES] = out[FEATURES].clip(-5, 5)
    return out.reset_index()


def universe(p, year, published, only_published):
    return p[p["factor"].map(published) < year] if only_published else p


def model(family, config, seed):
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=config))
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=config, alpha=1.0, learning_rate_init=1e-3, batch_size=1024, max_iter=60,
                                                        early_stopping=True, n_iter_no_change=5, random_state=seed))


def fit_predict(family, config, seed, x, y, now):
    return model(family, config, seed).fit(x, y).predict(now)


def predict(p, published, family, config, window, only_published, seeds=SEEDS):
    """Điểm cho từng (t, nhân tố) với t+1 trong `window`; học lại đầu mỗi năm."""
    first, last, out, jobs = pd.Period(window[0], "M"), pd.Period(window[1], "M"), [], []
    for year in range(first.year, last.year + 1):
        start, stop = pd.Period(f"{year - 1}-12", "M"), min(pd.Period(f"{year}-11", "M"), last - 1)
        known = universe(p, year, published, only_published)
        now = known[(known["t"] >= start) & (known["t"] <= stop)]
        train = known[known["t"] < start].dropna(subset=["y"])
        if now["factor"].nunique() < MIN_FACTORS:
            continue
        if family == "momentum":
            out.append(now.assign(score=now[config[0]]))
            continue
        out.append(now)
        jobs += [delayed(fit_predict)(family, config, seed, train[FEATURES], train["y"], now[FEATURES])
                 for seed in range(seeds if family == "mlp" else 1)]
    if jobs:
        done = Parallel(n_jobs=3 if family == "mlp" else 1)(jobs)
        each = len(done) // len(out)
        for i, now in enumerate(out):
            scores = done[i * each:(i + 1) * each]
            out[i] = now.assign(score=np.mean(scores, axis=0), **({f"seed{k}": s for k, s in enumerate(scores)} if each > 1 else {}))
    return pd.concat(out, ignore_index=True)


def book(scored, pick="top", column="score", bps=LEG_BPS):
    """Lãi tháng t+1 sau phí đổi nhân tố. Tỷ trọng nghịch đảo biến động, tổng 1; mỗi nhân tố có hai chân."""
    rows, held = {}, pd.Series(dtype=float)
    for t, g in scored.groupby("t"):
        inverse, rank = pd.Series(1 / g["vol"].to_numpy(), g["factor"]), pd.Series(g[column].to_numpy(), g["factor"]).rank(pct=True, method="first")
        top, low = inverse[rank > 2 / 3], inverse[rank <= 1 / 3]
        w = {"top": lambda: top / top.sum(), "all": lambda: inverse / inverse.sum(),
             "spread": lambda: pd.concat([top / top.sum(), -low / low.sum()])}[pick]()
        if len(w) == 0:
            continue
        cost = w.sub(held, fill_value=0).abs().sum() * 2 * bps / 1e4
        nxt = pd.Series(g["next"].to_numpy(), g["factor"]).reindex(w.index).fillna(0)
        rows[t + 1], held = (w * nxt).sum() - cost, w
    return pd.Series(rows)


def ic(scored, column="score"):
    """Rank IC từng tháng giữa điểm và lãi đã chia biến động."""
    s = scored.dropna(subset=["y"])
    a, b = s.groupby("t")[column].rank(), s.groupby("t")["y"].rank()
    return a.groupby(s["t"]).corr(b).dropna()


def evaluate(scored, tag):
    top, every, spread, c = book(scored), book(scored, "all"), book(scored, "spread"), ic(scored)
    zero = top * 0
    a, b, s = stats(top, zero), stats(every, zero), stats(spread, zero)
    boot = bootstrap_sharpe(top, 12, every, block=12, n_boot=10000)
    row = tag | {"from": str(top.index[0]), "to": str(top.index[-1]), "factors_avg": scored.groupby("t").size().mean(),
                 "ic": c.mean(), "ic_t": newey_west(c)[1], "top_sharpe": a["sharpe"], "top_cagr": a["cagr"], "top_max_drawdown": a["max_drawdown"],
                 "all_sharpe": b["sharpe"], "all_cagr": b["cagr"], "all_max_drawdown": b["max_drawdown"], "d_sharpe": a["sharpe"] - b["sharpe"],
                 "d_sharpe_low": boot["diff_low"], "d_sharpe_high": boot["diff_high"], "p_1phia": boot["p_diff_le_0"],
                 "spread_sharpe": s["sharpe"], "spread_cagr": s["cagr"], "spread_max_drawdown": s["max_drawdown"], "spread_t": newey_west(spread)[1]}
    seeds = [k for k in scored if k.startswith("seed")]
    if seeds:
        each = [stats(book(scored, column=k), zero)["sharpe"] for k in seeds]
        row |= {"seed_sharpe_min": min(each), "seed_sharpe_max": max(each), "seed_sharpe_sd": float(np.std(each, ddof=1))}
    return row, {"top": top, "all": every, "spread": spread, "ic": c.set_axis(c.index + 1)}


def study(stage, configs, universes, kind="VWforce"):
    r, published = load(kind)
    p, rows, lines = panel(r), [], {}
    for only in universes:
        for family, options in configs.items():
            for name, config in options.items():
                path = OUT.parents[2] / ".cache" / "lab_lich-su" / f"{stage}_{kind}_{name}_{only}.parquet"
                if path.exists():
                    scored = pd.read_parquet(path)
                else:
                    scored = predict(p, published, family, config, WINDOWS[stage], only)
                    scored.to_parquet(path)
                tag = {"stage": stage, "data": kind, "universe": "cong_bo" if only else "tat_ca", "family": family, "config": name}
                row, line = evaluate(scored, tag)
                rows.append(row)
                lines |= {f"{tag['universe']}|{name}|{k}": v for k, v in line.items() if k != "all"} | {f"{tag['universe']}|all": line["all"]}
                print({k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows), lines


def save(table, lines, stage, note):
    write(table, f"L1c_{stage}.csv")
    if lines:
        curves(lines, f"curves_L1c_{stage}.csv")
    log([{"name": f"L1c_{x.config}", "config": f"{x['data']} {x.universe} top 1/3", "window": f"{stage} {x['from']}..{x.to}",
          "sharpe": x.top_sharpe, "cagr": x.top_cagr, "max_drawdown": x.top_max_drawdown, "ghi_chu": note} for _, x in table.iterrows()])


def find():
    table, lines = study("tim", CONFIGS, (True, False))
    save(table, lines, "tim", "long-short, trước phí nội bộ nhân tố")
    honest = table[table["universe"] == "cong_bo"]
    chosen = honest.loc[honest.groupby("family")["top_sharpe"].idxmax()].set_index("family")["config"].to_dict()
    (OUT / "KHOA_L1c.json").write_text(json.dumps({"chosen": chosen, "rule": __doc__.split("Luật chọn")[1].strip()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("KHÓA", chosen)


def check():
    chosen = json.loads((OUT / "KHOA_L1c.json").read_text(encoding="utf-8"))["chosen"]
    configs = {f: {c: CONFIGS[f][c]} for f, c in chosen.items()}
    table, lines = study("kiem", configs, (True, False))
    more, _ = study("kiem", configs, (True,), "ME20")
    table = pd.concat([table, more], ignore_index=True)
    main = (table["data"] == "VWforce") & (table["universe"] == "cong_bo")
    table.loc[main, "p_holm"] = holm(table.loc[main, "p_1phia"])
    save(table, lines, "kiem", "bản đã khóa; long-short, trước phí nội bộ nhân tố")


def placebo():
    """Xáo mục tiêu trong từng tháng (IC phải quanh 0) và cài tín hiệu giả vào mục tiêu đã xáo (phải tìm ra)."""
    r, published = load()
    p, rows, rng = panel(r), [], np.random.default_rng(0)
    p = p.assign(y=p.groupby("t")["y"].transform(lambda v: rng.permutation(v.to_numpy())))
    z = p.groupby("t")["r12"].transform(lambda v: (v - v.mean()) / v.std())
    for strength in (0.0, 0.03, 0.10):
        q = p.assign(y=p["y"] + strength * z)
        for family, name in (("ridge", "ridge_100"), ("mlp", "mlp_16")):
            scored = predict(q, published, family, CONFIGS[family][name], WINDOWS["tim"], False, seeds=1)
            c, truth = ic(scored), ic(q[q["t"].isin(scored["t"].unique())].assign(score=z), "score")
            rows.append({"cai_tin_hieu": strength, "model": name, "ic": c.mean(), "ic_t": newey_west(c)[1], "ic_neu_biet_truoc_dang_tin_hieu": truth.mean()})
            print(rows[-1], flush=True)
    write(pd.DataFrame(rows), "L1c_phep_thu_gia.csv")


def inspect():
    """Chỉ đo, không chọn lại: tách phí đổi nhân tố và từng giai đoạn cho các bản đã khóa, từ điểm đã lưu."""
    chosen, rows = json.loads((OUT / "KHOA_L1c.json").read_text(encoding="utf-8"))["chosen"], []
    for stage, name in [(s, n) for s in WINDOWS for n in chosen.values()]:
        scored = pd.read_parquet(OUT.parents[2] / ".cache" / "lab_lich-su" / f"{stage}_VWforce_{name}_True.parquet")
        c = ic(scored)
        c.index += 1
        for a, b in {"tim": [("1986-01", "1999-12")], "kiem": [("2000-01", "2024-11"), ("2000-01", "2009-12"), ("2010-01", "2024-11")]}[stage]:
            row = {"config": name, "from": a, "to": b, "ic": c.loc[a:b].mean(), "ic_t": newey_west(c.loc[a:b])[1]}
            for pick in ("top", "all", "spread"):
                gross, net = book(scored, pick, bps=0).loc[a:b], book(scored, pick).loc[a:b]
                row |= {f"{pick}_sharpe_truoc_phi": stats(gross, gross * 0)["sharpe"], f"{pick}_sharpe_sau_phi": stats(net, net * 0)["sharpe"],
                        f"{pick}_lai_tb_nam_truoc_phi": gross.mean() * 12, f"{pick}_phi_nam": (gross - net).mean() * 12}
            rows.append(row)
    write(pd.DataFrame(rows), "L1c_tach_phi.csv")
    print(pd.DataFrame(rows).round(3).T.to_string())


if __name__ == "__main__":
    {"soi": inspect, "tim": find, "kiem": check, "gia": placebo}[sys.argv[1]]()
