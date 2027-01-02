"""Vòng V2 (PHUONG_AN_V2.md): chạy V1-V6 đúng đăng ký, mỗi phương án có và không có đặc trưng mới.

Chỉ đọc dữ liệu trước mốc holdout. Ghi experiments.csv (stage V2), report/v2.html, report/v2.csv.
"""
import hashlib
import os
import pickle
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alpha import ml, ml_v2
from data import io
from data.config import ROOT, cache_dir, data_dir, load_config
from data.download import parse_french
from data.schema import validate
from evaluation.metrics import daily_rf, performance, trading
from evaluation.statistics import (LEDGER, TRIAL_KEY, bootstrap_sharpe, deflated_sharpe, pbo, real_data_dir)
from portfolio import har, tilt

from . import pipeline
from .build import html_table, page
from .models import buy_once, formula_weights, key_of

PLANS = {"V1": "V1. Ridge, đặc trưng cũ + mới", "V2": "V2. LightGBM, đặc trưng cũ + mới",
         "V3": "V3. Trung bình hạng Ridge + LightGBM, nhãn 1-3-6 tháng", "V4": "V4. Chỉ số có nghiêng (điểm V3)",
         "V5": "V5. S&P 500, tỷ trọng theo dự báo biến động", "V6": "V6. V4 nhân tỷ trọng V5"}
SELECTING = ("V1", "V2", "V3", "V4", "V6")  # phương án có chọn mã: phải qua quy tắc IC
OLD_SUFFIX = "_khong_moi"
BENCH = "sp500"
SPLIT = pd.Timestamp("2019-12-31")
MIN_COVERAGE = 0.80
TEST_FROM = pd.Timestamp("2015-12-31")  # trước 2016 bảng V2 phủ giá dưới 80% thành viên: chỉ để học
D31_START = pd.Timestamp("2019-12-31")  # đoạn của số Ridge cũ
MAX_WORKERS = "2"  # máy 16 GB đã cạn
TABLES = {"stocks_prices": "prices", "stocks_benchmark": "benchmark", "fundamentals": "fundamentals",
          "membership": "membership", "splits": "splits", "issuers": "issuers"}


# ---------- dữ liệu ----------

def v2_dir():
    return data_dir() / "processed" / "stocks_v2"


def load():
    """Các bảng stocks_v2, cắt trước mốc holdout."""
    cut = io.holdout_start()
    out = {}
    for table, name in TABLES.items():
        df = validate(pd.read_parquet(v2_dir() / f"{name}.parquet"), table)
        column = {"stocks_prices": "date", "stocks_benchmark": "date", "fundamentals": "filed"}.get(table)
        out[name] = df[df[column] < cut].reset_index(drop=True) if column else df
    bench = load_config("strategy")["stocks"]["benchmark"]
    out["benchmark"] = out["benchmark"][out["benchmark"]["symbol"] == bench].reset_index(drop=True)
    new = pd.read_parquet(v2_dir() / "features_new.parquet")
    out["features_new"] = new[new["date"] < cut].reset_index(drop=True)
    out["issuers"] = dict(zip(out["issuers"]["symbol"], out["issuers"]["issuer"]))
    return out


def load_factors():
    """rf cả lịch sử từ file French đã tải (bảng factors hiện tại chỉ từ 2016), cắt trước holdout."""
    path = data_dir() / "raw" / "french" / "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
    if not path.exists():
        return io.load_factors()
    with zipfile.ZipFile(path) as z:
        table = parse_french(z.read(z.namelist()[0]).decode("latin-1"))
    table = table.reset_index() if "date" not in table.columns else table
    return table[table["date"] < io.holdout_start()].reset_index(drop=True)


def data_hash():
    h = hashlib.sha1()
    for path in sorted(v2_dir().glob("*.parquet")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:10]


def build(data):
    """Đặc trưng cũ (như vòng trước) ghép đặc trưng mới. Trả (bảng, sectors, tên cột mới)."""
    bundle = pipeline.build_features("stocks", data)
    new = data["features_new"]
    columns = [c for c in new.columns if c not in ("date", "symbol")]
    features = bundle["features"].merge(new, on=["date", "symbol"], how="left", validate="one_to_one")
    features[columns] = features[columns].astype(float)
    return features, bundle["sectors"], columns


def cached_build(data):
    h = hashlib.sha1(data_hash().encode())
    for path in [*sorted((ROOT / "features").glob("*.py")), ROOT / "report" / "pipeline.py", Path(__file__)]:
        h.update(path.read_bytes())
    path = cache_dir() / "v2" / f"features_{h.hexdigest()[:16]}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    out = build(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def start_date(features):
    """Tháng đầu có ít nhất 80% mã trong vũ trụ có lợi nhuận/giá (đặc trưng tài chính đủ)."""
    share = features.groupby("date")["ep"].apply(lambda s: s.notna().mean())
    ok = share[share >= MIN_COVERAGE]
    if ok.empty:
        raise ValueError(f"không tháng nào đủ {MIN_COVERAGE:.0%} mã có số liệu tài chính")
    return ok.index[0]


# ---------- mô hình và danh mục ----------

def walk_all(features, prices, cfg, new_columns, start, grid=None):
    """{(có đặc trưng mới, kỳ nhãn): kết quả walk_forward}."""
    out = {}
    for with_new in (True, False):
        columns = ml.FEATURES + (list(new_columns) if with_new else [])
        for horizons in ((3,), (1, 3, 6)):
            out[with_new, horizons] = ml_v2.walk_forward(features, prices, cfg, columns, horizons, grid=grid,
                                                         mapper=pipeline.pmap, start=start)
    return out


def cached_walk(features, prices, cfg, new_columns, start):
    """Như walk_all, lưu lại để chạy tiếp nếu tiến trình bị dừng."""
    h = hashlib.sha1(f"{data_hash()} {sorted(cfg.items())} {start} {len(features)}".encode())
    for path in (ROOT / "alpha" / "ml_v2.py", ROOT / "alpha" / "ml.py"):
        h.update(path.read_bytes())
    path = cache_dir() / "v2" / f"walk_{h.hexdigest()[:16]}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    out = walk_all(features, prices, cfg, new_columns, start)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def plan_scores(runs, with_new):
    """{V1, V2, V3: (bảng điểm, samples, kỳ nhãn)}."""
    short, long = runs[with_new, (3,)], runs[with_new, (1, 3, 6)]
    return {"V1": (short["scores"]["ridge"], short["samples"], (3,)),
            "V2": (short["scores"]["lgbm"], short["samples"], (3,)),
            "V3": (long["scores"]["mean"], long["samples"], (1, 3, 6))}


def common_start(runs):
    """Ngày test đầu chung: mọi phương án so trên cùng một đoạn."""
    return max(table["signal_date"].min() for r in runs.values() for table in r["scores"].values())


def dates_of(data, freq, start, features):
    have = set(features["date"])
    return [d for d in pipeline.signal_dates(data["prices"]["date"], freq) if d >= start and d in have]


def portfolios(data, features, sectors, runs, start):
    """{tên: (nguồn giá, weights)} cho V1-V6, bản không đặc trưng mới và mốc."""
    bench = data["benchmark"]
    quarters, months = (dates_of(data, f, start, features) for f in ("Q", "M"))
    caps = features[["date", "symbol", "market_cap"]]
    scales = har.exposure(bench, months)
    out = {BENCH: ("index", buy_once(start, bench["symbol"].iloc[0])), "V5": ("index", har.weights(bench, months))}
    logs = {}
    for with_new in (True, False):
        suffix = "" if with_new else OLD_SUFFIX
        scores = plan_scores(runs, with_new)
        for name, (table, _, _) in scores.items():
            table = table[table["signal_date"].isin(quarters)]
            out[name + suffix] = ("stocks", formula_weights(table, data, {"sectors": sectors}, "optimize"))
        tilted, logs["V4" + suffix] = tilt.tilt_weights(scores["V3"][0], caps, data["prices"], sectors, quarters)
        out["V4" + suffix] = ("stocks", tilted)
        out["V6" + suffix] = ("stocks", har.scale(tilted, scales, months))
    return out, logs


def backtest(data, specs, factors, scenarios=("base", "cost2x")):
    """{tên: {kịch bản: (đường vốn, turnover và phí)}}; chạy lần lượt để đỡ RAM."""
    costs = pipeline.scenario_costs()
    index = data["benchmark"].assign(volume=1e15)
    out = {}
    for name, (source, weights) in specs.items():
        prices = index if source == "index" else data["prices"]
        out[name] = {}
        for s in scenarios:
            rate = daily_rf(factors, pd.DatetimeIndex(prices["date"].unique()).sort_values(), 252)
            r = pipeline.run_backtest(weights, prices, costs[s], costs[s]["initial_capital_usd"], market="stocks",
                                      cash_rate=rate)
            out[name][s] = (r.equity.set_index("date")["equity"], trading(r))
    return out


# ---------- chỉ số và quy tắc ----------

def segment(equity, start=None, end=None):
    """Đoạn đường vốn; đoạn sau lấy thêm điểm cuối của đoạn trước làm gốc."""
    if start is not None:
        equity = equity[equity.index >= start]
    if end is not None:
        equity = equity[equity.index <= end]
    return equity


def stats(equity, factors):
    if len(equity) < 60:
        return {"cagr": np.nan, "sharpe": np.nan, "max_drawdown": np.nan}
    s = performance(equity, 252, daily_rf(factors, equity.index, 252))
    return {k: s[k] for k in ("cagr", "sharpe", "max_drawdown")}


def evaluate_rules(curves, factors, ic):
    """curves: {tên: {kịch bản: (đường vốn, ...)}}; ic: {tên: (trung bình, t, số tháng)}. Quy tắc chốt trước."""
    bench = curves[BENCH]
    split = bench["base"][0].index
    split = split[split <= SPLIT].max() if (split <= SPLIT).any() else None
    rows = []
    for name, result in curves.items():
        row = {"name": name}
        equity = result["base"][0]
        row |= stats(equity, factors)
        row |= {"sharpe_2x": stats(result["cost2x"][0], factors)["sharpe"], "turnover": result["base"][1]["turnover"]}
        for label, part in (("truoc2020", (None, split)), ("tu2020", (split, None))):
            values = stats(segment(equity, *part), factors) if split is not None or label == "tu2020" else \
                {"cagr": np.nan, "sharpe": np.nan, "max_drawdown": np.nan}
            row |= {f"{k}_{label}": v for k, v in values.items()}
        row["ic"], row["t_ic"], row["thang_ic"] = ic.get(name, (np.nan, np.nan, 0))
        rows.append(row)
    t = pd.DataFrame(rows).set_index("name")
    b = t.loc[BENCH]
    t["dk1"] = ((t["sharpe"] > b["sharpe"]) & (t["sharpe_2x"] > b["sharpe_2x"])
                & (t["max_drawdown"] <= b["max_drawdown"] + 1e-12))
    selecting = t.index.str.replace(OLD_SUFFIX, "").isin(SELECTING)
    t["dk2"] = np.where(selecting, (t["ic"] > 0) & (t["t_ic"] > 2), True)
    post = t["sharpe_tu2020"] > b["sharpe_tu2020"]
    pre = t["sharpe_truoc2020"] > b["sharpe_truoc2020"] if np.isfinite(b["sharpe_truoc2020"]) else True
    t["dk3"] = post & pre
    t["dat"] = t["dk1"] & t["dk2"].astype(bool) & t["dk3"]
    t.loc[BENCH, ["dk1", "dk2", "dk3", "dat"]] = False
    return t


def excess(equity, factors):
    r = equity.pct_change().dropna()
    return r - daily_rf(factors, r.index, 252)


def reliability(table, curves, factors, trial_sharpes):
    base = excess(curves[BENCH]["base"][0], factors)
    rows, returns = {}, {}
    for name in table.index.drop(BENCH):
        r = excess(curves[name]["base"][0], factors)
        boot = bootstrap_sharpe(r, 252, base, block=21)
        rows[name] = {"diff": boot["diff"], "diff_low": boot["diff_low"], "diff_high": boot["diff_high"],
                      "dsr": deflated_sharpe(r, trial_sharpes, 252)["dsr"]}
        if name in PLANS:
            returns[name] = r
    return table.join(pd.DataFrame(rows).T), pbo(pd.DataFrame(returns))["pbo"]


def log_v2(path, rows):
    """Ghi sổ như evaluation.statistics.log_trials nhưng hash dữ liệu là của stocks_v2. Trả sổ sau khi gộp."""
    path = Path(path)
    new = pd.DataFrame(rows).assign(stage="V2", market="stocks", time=datetime.now().strftime("%Y-%m-%d %H:%M"),
                                    data=data_hash(), note="")
    if path.exists():
        old = pd.read_csv(path, dtype={"config": str, "data": str, "note": str})
        old[["data", "note"]] = old[["data", "note"]].fillna("")
        seen = set(old[TRIAL_KEY].itertuples(index=False, name=None))
        new["note"] = ["chạy lại, không tính thêm lần thử" if k in seen else ""
                       for k in new[TRIAL_KEY].itertuples(index=False, name=None)]
        new = pd.concat([old, new[old.columns]], ignore_index=True)
    if path.resolve() != LEDGER.resolve() or data_dir().resolve() == real_data_dir().resolve():
        new.to_csv(path, index=False, float_format="%.6f")
    else:
        print(f"Không ghi {path.name}: QF_DATA_DIR không phải thư mục dữ liệu thật.")
    return new.drop_duplicates(TRIAL_KEY, keep="last")


def d31_check(data, features, sectors, held, cfg, factors, grid=None):
    """D31: Ridge đặc trưng cũ, học từ ml.start như vòng trước, trên bảng V2 (đã bỏ giá sai của SW, AMCR)."""
    ridge = [g for g in (grid or ml.param_grid()) if g[0] == "ridge"]
    scores = ml_v2.walk_forward(features, held, cfg, ml.FEATURES, (3,), grid=ridge, start=cfg["start"])["scores"]["ridge"]
    first = max(scores["signal_date"].min(), D31_START)
    quarters = dates_of(data, "Q", first, features)
    weights = formula_weights(scores[scores["signal_date"].isin(quarters)], data, {"sectors": sectors}, "optimize")
    index = buy_once(first, data["benchmark"]["symbol"].iloc[0])
    curves = backtest(data, {"ridge": ("stocks", weights), BENCH: ("index", index)}, factors)
    return {name: {**stats(c["base"][0], factors), "sharpe_2x": stats(c["cost2x"][0], factors)["sharpe"]}
            for name, c in curves.items()}


# ---------- chạy ----------

def run_v2(data=None, factors=None, out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", grid=None,
           cfg=None):
    real = data is None
    os.environ.setdefault("QF_WORKERS", MAX_WORKERS)
    cfg = cfg or load_config("strategy")["ml"]
    features, sectors, new_columns = cached_build(data := load()) if data is None else build(data)
    factors = load_factors() if factors is None else factors
    start_train = start_date(features)
    held = data["prices"]
    held = held[held["symbol"].isin(features["symbol"].unique())][["date", "symbol", "adj_close"]]
    runs = cached_walk(features, held, cfg, new_columns, start_train) if real else \
        walk_all(features, held, cfg, new_columns, start_train, grid)
    start = max(common_start(runs), TEST_FROM)
    specs, logs = portfolios(data, features, sectors, runs, start)
    curves = backtest(data, specs, factors)

    ic = {}
    for with_new in (True, False):
        suffix = "" if with_new else OLD_SUFFIX
        for name, (scores, samples, horizons) in plan_scores(runs, with_new).items():
            scores = scores[scores["signal_date"] >= start]
            ic[name + suffix] = ml_v2.ic_stats(ml_v2.monthly_ic(samples, scores), horizons)
        ic["V4" + suffix] = ic["V6" + suffix] = ic["V3" + suffix]
    table = evaluate_rules(curves, factors, ic)

    # bộ tham số: mỗi bộ một lần thử, chia đều, chỉ chi phí gốc, không dùng để chọn
    quarters = dates_of(data, "Q", start, features)
    sets = {}
    for (with_new, horizons), r in runs.items():
        for n, scores in r["trials"].items():
            name = f"V{'3' if len(horizons) > 1 else '12'}_{r['grid'][n][0]}_set{n}{'' if with_new else OLD_SUFFIX}"
            w = formula_weights(scores[scores["signal_date"].isin(quarters)], data, {"sectors": sectors}, "equal")
            result = backtest(data, {name: ("stocks", w)}, factors, ("base",))[name]["base"]
            sets[name] = stats(result[0], factors)

    def row(name, s, columns):
        return {"name": name, "config": key_of(name, start.date(), ",".join(columns), "v2"), "sharpe": s["sharpe"],
                "cagr": s["cagr"], "max_drawdown": s["max_drawdown"]}

    d31 = d31_check(data, features, sectors, held, cfg, factors, grid)
    columns = [*ml.FEATURES, *new_columns]
    rows = [row(n, table.loc[n], columns) for n in table.index.drop(BENCH)]
    rows += [row(n, s, columns) for n, s in sets.items()]
    rows.append(row("D31_ridge_cu_tren_bang_v2", d31["ridge"], ml.FEATURES))
    ledger = log_v2(experiments, rows)
    trials = ledger[ledger["market"] == "stocks"]
    table, overfit = reliability(table, curves, factors, trials["sharpe"])

    short = runs[True, (3,)]["samples"]
    test_dates = [d for d in short["date"].unique() if d >= start]
    by_feature = ml_v2.feature_ic(short, test_dates, new_columns)
    coverage = features.groupby(features["date"].dt.year)[new_columns].apply(lambda g: g.notna().mean())
    out = {"d31": d31, "table": table, "feature_ic": by_feature, "coverage": coverage, "pbo": overfit,
           "n_trials": len(trials), "start": start, "train_start": start_train, "logs": logs, "curves": curves,
           "choices": pd.concat([r["choices"].assign(moi=w, ky=str(h)) for (w, h), r in runs.items()])}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "v2.csv", float_format="%.4f")
    by_feature.to_csv(out_dir / "v2_ic.csv", index=False, float_format="%.4f")
    out["path"] = render(out, out_dir / "v2.html")
    return out


def _label(name):
    if name == BENCH:
        return "Mốc: S&P 500 (tính cả cổ tức)"
    base = name.replace(OLD_SUFFIX, "")
    return PLANS[base] + (" (KHÔNG đặc trưng mới)" if name.endswith(OLD_SUFFIX) else "")


def _show(table, columns):
    names = {"cagr": "Lãi/năm", "sharpe": "Sharpe", "sharpe_2x": "Sharpe phí x2", "max_drawdown": "Giảm sâu nhất",
             "turnover": "Mua bán/năm", "ic": "Rank IC", "t_ic": "t (NW)", "diff": "Chênh Sharpe", "diff_low": "Thấp",
             "diff_high": "Cao", "dsr": "Deflated Sharpe", "dk1": "ĐK1", "dk2": "ĐK2", "dk3": "ĐK3", "dat": "Đạt"}
    t = table[columns].copy()
    for c in t.columns.intersection(["dk1", "dk2", "dk3", "dat"]):
        t[c] = t[c].map(lambda v: "có" if v else "không").astype(object)
    t.index = [_label(i) for i in t.index]
    percent = ["Lãi/năm", "Giảm sâu nhất", "Mua bán/năm"]
    for part in ("truoc2020", "tu2020"):
        names |= {f"cagr_{part}": "Lãi/năm", f"sharpe_{part}": "Sharpe", f"max_drawdown_{part}": "Giảm sâu nhất"}
    return html_table(t.rename(columns=names).rename_axis("Phương án").reset_index(), percent, 3)


def render(out, path):
    t = out["table"]
    main = t.loc[[BENCH, *[p for p in PLANS if p in t.index]]]
    passed = [p for p in PLANS if t.loc[p, "dat"]]
    end = out["curves"][BENCH]["base"][0].index[-1]
    body = (f"<p class='note'>Đoạn test {out['start']:%d/%m/%Y} đến {end:%d/%m/%Y}, sau phí. Học từ "
            f"{out['train_start']:%m/%Y}. 24 tháng kiểm cuối không được đọc.</p>"
            f"<p><b>{'Đạt quy tắc: ' + ', '.join(passed) if passed else 'Không phương án nào đạt quy tắc đã chốt.'}"
            f"</b> PBO {out['pbo']:.0%}, số lần thử cổ phiếu (cũ và mới) {out['n_trials']}.</p>"
            "<h2>Đoạn gộp</h2>" + _show(main, ["cagr", "sharpe", "sharpe_2x", "max_drawdown", "turnover", "ic", "t_ic",
                                               "dk1", "dk2", "dk3", "dat"])
            + "<h2>Độ tin cậy</h2>" + _show(main.drop(index=BENCH), ["diff", "diff_low", "diff_high", "dsr"])
            + "<h2>Trước 2020 (bằng chứng chính)</h2>"
            + _show(main, ["cagr_truoc2020", "sharpe_truoc2020", "max_drawdown_truoc2020"])
            + "<h2>2020-2024</h2>" + _show(main, ["cagr_tu2020", "sharpe_tu2020", "max_drawdown_tu2020"])
            + "<h2>D31: Ridge cũ trên bảng V2 (từ 2020)</h2>"
            + html_table(pd.DataFrame(out["d31"]).T.rename_axis("ten").reset_index(), ["cagr", "max_drawdown"], 3)
            + "<h2>Không có đặc trưng mới</h2>"
            + _show(t.loc[[i for i in t.index if i.endswith(OLD_SUFFIX)]],
                    ["cagr", "sharpe", "sharpe_2x", "max_drawdown", "ic", "t_ic", "sharpe_truoc2020",
                     "sharpe_tu2020"])
            + "<h2>IC từng đặc trưng mới (nhãn 3 tháng, đoạn test)</h2>" + html_table(out["feature_ic"], ["do_phu"], 3)
            + "<h2>Độ phủ đặc trưng mới theo năm</h2>"
            + html_table(out["coverage"].rename_axis("nam").reset_index(), list(out["coverage"].columns)))
    return page("Vòng V2: dữ liệu mới, mô hình mới", body, path)
