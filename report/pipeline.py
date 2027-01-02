"""Ghép dữ liệu -> đặc trưng -> điểm -> backtest. Mọi hàm đọc cắt holdout theo mặc định."""
import hashlib
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from alpha import crypto as alpha_crypto
from alpha import stocks as alpha_stocks
from data import io
from data.config import ROOT, cache_dir, load_config
from engine.backtest import run_backtest, save_result
from engine.costs import scale_costs
from evaluation.metrics import daily_rf, performance, trading
from features.fundamental import fundamental_features
from features.price import price_features, signal_dates
from features.universe import crypto_universe, one_class, stock_universe
from portfolio.construct import METHODS, build_weights

SCENARIOS = {"base": "Chi phí gốc", "cost2x": "Chi phí gấp đôi", "haircut30": "Mã hết giá mất thêm 30% (cổ phiếu: không áp được, dữ liệu thiếu hẳn mã đã rời sàn)"}
PERIODS = {"stocks": 252, "crypto": 365}
ENGINE_MARKET = {"stocks": "stocks", "crypto": "crypto_spot"}
TABLES = {"stocks": ["stocks_prices", "stocks_benchmark", "fundamentals", "membership", "splits", "issuers"],
          "crypto": ["crypto_spot"]}
CAPITALS = [1e4, 1e6, 1e8, 1e9, 1e10]
FUTURES_VARIANTS = {  # tên -> (dùng phần short, đòn bẩy)
    "long_1x": (False, 1), "long_2x": (False, 2), "long_short_1x": (True, 1), "long_short_2x": (True, 2)}


def load(market):
    if market == "stocks":
        return {"prices": io.load_prices("stocks"), "benchmark": io.load_benchmark("stocks"),
                "fundamentals": io.load_fundamentals(), "membership": io.load_membership(),
                "splits": io.load_splits()}
    return {"prices": io.load_prices("crypto_spot"), "benchmark": io.load_benchmark("crypto")}


def load_issuers():
    """{mã: công ty phát hành}; các hạng cổ phiếu của một công ty chung một giá trị."""
    table = io.load_issuers()
    return dict(zip(table["symbol"], table["issuer"]))


def build_features(market, data):
    """Đặc trưng và điểm cuối mỗi tháng: dict scores, log, sectors, universe, features."""
    cfg_data, cfg = load_config("data")["universe"], load_config("strategy")
    prices, benchmark = data["prices"], data["benchmark"]
    if market == "stocks":
        dates = signal_dates(prices["date"], "M")
        universe = stock_universe(prices, data["membership"], data["splits"], dates, cfg_data["stocks"])
        members = prices[prices["symbol"].isin(universe["symbol"].unique())]
        pf = price_features(members, benchmark, dates, "stocks", cfg_data["stocks"]["adv_window_days"])
        ff = fundamental_features(data["fundamentals"], members, data["splits"], dates)
        features = universe.merge(pf, on=["date", "symbol"]).merge(ff, on=["date", "symbol"], how="left")
        features = one_class(features, data["issuers"] if "issuers" in data else load_issuers())
        scores, log = alpha_stocks.score(features, cfg["stocks"]["weights"], cfg["preprocess"]["winsorize"])
        bad = features[features["bad_mcap"].fillna(False).astype(bool)]
        extra = [(d, f"vốn hóa phi lý, coi là thiếu: {','.join(g['symbol'])}") for d, g in bad.groupby("date")]
        log = pd.concat([log, pd.DataFrame(extra, columns=log.columns)], ignore_index=True)
        sectors = data["membership"].sort_values("start_date").groupby("symbol")["sector"].last().to_dict()
    else:
        dates = signal_dates(prices["date"], "M", crypto=True)
        universe = crypto_universe(prices, dates, cfg_data["crypto"])
        members = prices[prices["symbol"].isin(universe["symbol"].unique())]
        pf = price_features(members, benchmark, dates, "crypto", cfg_data["crypto"]["volume_window_days"],
                            cfg["crypto"]["trend_ma_days"])
        features = universe.merge(pf, on=["date", "symbol"])
        scores = alpha_crypto.score(features, f"mom_{cfg['crypto']['momentum_months']}")
        # ngày có vũ trụ nhưng không coin nào đạt xu hướng vẫn là một kỳ (toàn tiền mặt)
        log = pd.DataFrame({"signal_date": features["date"].unique()})
        log["message"] = "kỳ có vũ trụ"
        sectors = None
    return {"scores": scores, "log": log, "sectors": sectors, "universe": universe, "features": features}


def monthly_scores(market, data):
    bundle = build_features(market, data)
    return bundle["scores"], bundle["log"], bundle["sectors"]


def cache_key(market):
    """Hash của dữ liệu, config, code và phiên bản thư viện."""
    h = hashlib.sha1(f"{market} {pd.__version__} {np.__version__}".encode())
    paths = [io.table_path(t) for t in TABLES[market]]
    for folder in ("features", "alpha", "data", "risk"):
        paths += sorted((ROOT / folder).glob("*.py"))
    paths += [ROOT / "report" / "pipeline.py", *sorted((ROOT / "config").glob("*.yaml"))]
    for path in paths:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def cached_features(market, data=None):
    """Như build_features trên dữ liệu trong QF_DATA_DIR, lưu lại theo cache_key."""
    path = cache_dir() / "features" / f"{market}_{cache_key(market)}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    bundle = build_features(market, data or load(market))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(temp, "wb") as f:
        pickle.dump(bundle, f)
    os.replace(temp, path)
    return bundle


MAX_WORKERS = 3  # máy 16 GB (COMMON mục 20)


def workers():
    return min(int(os.environ.get("QF_WORKERS", MAX_WORKERS)), MAX_WORKERS, os.cpu_count() or 1)


def pmap(fn, tasks):
    """fn(*task) cho từng task, tối đa workers() tiến trình."""
    n = min(workers(), len(tasks))
    if n <= 1:
        return [fn(*task) for task in tasks]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=n) as pool:
        return list(pool.map(fn, *zip(*tasks)))


def rebalance_dates(market, data, scores, log):
    """Ngày tín hiệu dùng cho backtest."""
    if market == "stocks":
        quarters = set(signal_dates(data["prices"]["date"], "Q"))
        return sorted(d for d in scores["signal_date"].unique() if pd.Timestamp(d) in quarters)
    ready = scores["signal_date"].min()
    return sorted(d for d in log["signal_date"] if d >= ready)


def _benchmark_prices(market, data):
    bench = data["benchmark"].copy()
    if market == "stocks":
        bench["volume"] = 1e15  # chỉ số không có khối lượng: coi như thanh khoản vô hạn
    return bench


def scenario_costs():
    cfg = load_config("costs")
    return {"base": cfg, "cost2x": scale_costs(cfg, cfg["stress_multiplier"]),
            "haircut30": {**cfg, "delist_haircut": 0.3}}


def cash_rate(market, dates):
    """Lãi rf mỗi phiên trên lịch `dates`; không có bảng factors thì tiền mặt không sinh lãi."""
    if not io.table_path("factors").exists():
        return None
    days = pd.DatetimeIndex(pd.unique(dates)).sort_values()
    return daily_rf(io.load_factors(), days, PERIODS[market])


def evaluate(market, weights, prices, capital=None, scenarios=None):
    """Chạy một bảng weights qua mọi kịch bản chi phí: {kịch bản: BacktestResult}."""
    scenarios = scenarios or scenario_costs()
    capital = capital or load_config("costs")["initial_capital_usd"]
    rate = cash_rate(market, prices["date"])
    return {name: run_backtest(weights, prices, cost, capital, market=ENGINE_MARKET[market], cash_rate=rate)
            for name, cost in scenarios.items()}


def strategy_weights(market, method, data, bundle):
    """weights và log của một cách xây danh mục; method có thể là benchmark hoặc all_members."""
    scores, log = bundle["scores"], bundle["log"]
    dates = rebalance_dates(market, data, scores, log)
    if not dates:
        raise ValueError(f"{market}: không có ngày tín hiệu nào (thiếu dữ liệu?)")
    empty = pd.DataFrame(columns=["signal_date", "level", "message"])
    if method == "benchmark":
        name = data["benchmark"]["symbol"].iloc[0]
        return pd.DataFrame({"signal_date": [dates[0]], "symbol": name, "weight": 1.0}), empty
    if method == "all_members":  # tham chiếu: chia đều mọi thành viên trong vũ trụ
        members = bundle["universe"][bundle["universe"]["date"].isin(dates)]
        weight = 1 / members.groupby("date")["symbol"].transform("size")
        return pd.DataFrame({"signal_date": members["date"], "symbol": members["symbol"], "weight": weight}), empty
    return build_weights(scores[scores["signal_date"].isin(dates)], data["prices"], ENGINE_MARKET[market], method,
                         sectors=bundle["sectors"], benchmark=data["benchmark"] if market == "stocks" else None,
                         signal_dates=dates)


def method_names(market):
    return ["benchmark", *METHODS] + (["all_members"] if market == "stocks" else [])


def run_method(market, method, data=None, bundle=None):
    data = data or load(market)
    bundle = bundle or cached_features(market, data)
    weights, log = strategy_weights(market, method, data, bundle)
    prices = _benchmark_prices(market, data) if method == "benchmark" else data["prices"]
    scenarios = scenario_costs()
    if method == "all_members":  # tham chiếu hàng trăm mã: chỉ chạy chi phí gốc
        scenarios = {"base": scenarios["base"]}
    return {"market": market, "method": method, "weights": weights, "log": log,
            "runs": evaluate(market, weights, prices, scenarios=scenarios)}


def assemble(market, parts, bundle, save=True):
    """Gộp kết quả run_method thành bảng chỉ số."""
    runs = {(p["method"], s): r for p in parts for s, r in p["runs"].items()}
    factors = io.load_factors()
    periods = PERIODS[market]
    rows = []
    for (method, scenario), result in runs.items():
        equity = result.equity.set_index("date")["equity"]
        bench = runs[("benchmark", scenario)].equity.set_index("date")["equity"]
        rf = daily_rf(factors, equity.index, periods)
        stats = performance(equity, periods, rf, None if method == "benchmark" else bench)
        rows.append({"method": method, "scenario": scenario, "final_usd": equity.iloc[-1], **stats,
                     **trading(result)})
        if save:
            save_result(result, f"{market}_{method}_{scenario}")
    violations = [p["log"][p["log"]["level"] != "info"].assign(method=p["method"]) for p in parts
                  if p["method"] in METHODS]
    base = runs[("benchmark", "base")].equity["date"]
    return {"runs": runs, "table": pd.DataFrame(rows), "scores": bundle["scores"], "score_log": bundle["log"],
            "weights": {p["method"]: p["weights"] for p in parts},
            "violations": pd.concat(violations, ignore_index=True), "bundle": bundle,
            "benchmark": parts[0]["weights"]["symbol"].iloc[0], "start": base.iloc[0], "end": base.iloc[-1]}


def backtest_market(market, data=None, save=True):
    """Chạy trong một tiến trình (dữ liệu truyền vào thì không dùng cache)."""
    bundle = build_features(market, data) if data else cached_features(market)
    data = data or load(market)
    return assemble(market, [run_method(market, m, data, bundle) for m in method_names(market)], bundle, save)


def backtest_all(markets, save=True):
    """Chạy song song. Trả (kết quả theo thị trường, lỗi theo thị trường)."""
    ready, errors = [], {}
    for market in markets:
        missing = [t for t in TABLES[market] if not io.table_path(t).exists()]
        if missing:
            errors[market] = f"thiếu bảng {missing}; kiểm QF_DATA_DIR"
        else:
            ready.append(market)
    bundles = dict(zip(ready, pmap(cached_features, [(m,) for m in ready])))
    for market in list(ready):
        if bundles[market]["scores"].empty:
            errors[market] = "không có điểm nào"
            ready.remove(market)
    parts = pmap(run_method, [(m, method) for m in ready for method in method_names(m)])
    results = {m: assemble(m, [p for p in parts if p["market"] == m], bundles[m], save) for m in ready}
    return results, errors


def run_capacity(market, capital, weights):
    """Một mức vốn với cách chia đều, chi phí gốc."""
    data = load(market)
    result = evaluate(market, weights, data["prices"], capital, {"base": load_config("costs")})["base"]
    equity = result.equity.set_index("date")["equity"]
    stats = performance(equity, PERIODS[market])
    trades = trading(result)
    return {"market": market, "capital": capital, "cagr": stats["cagr"], "cost_per_year": trades["cost_per_year"],
            "partial_share": float((result.trades["status"] == "partial").mean()),
            "exposure": float(result.equity["gross_exposure"].mean())}


def futures_weights(long_weights, features, futures_prices, with_short, settings):
    """Long: như spot, chỉ coin có giá futures đúng ngày. Short: coin dưới trung bình 200 ngày, yếu nhất,
    mỗi coin max_short/n. Tổng |w| <= 1."""
    max_short, n = settings["max_short_gross"], settings["n_short"]
    available = futures_prices.groupby("date")["symbol"].agg(set)
    rows = []
    for date, g in long_weights.groupby("signal_date"):
        have = available.get(date, set())
        w = {s: v for s, v in zip(g["symbol"], g["weight"]) if s in have and v > 0}
        if with_short:
            f = features[(features["date"] == date) & features["symbol"].isin(have)]
            weak = f[~f["above_ma200"].astype(bool) & f["ma_ratio"].notna()].dropna(subset=["mom_6"])
            w.update({s: -max_short / n for s in weak.nsmallest(n, "mom_6")["symbol"]})
        gross = sum(map(abs, w.values()))
        scale = 1 / gross if gross > 1 else 1.0
        rows += [(date, s, v * scale) for s, v in sorted(w.items())] or [(date, "CASH", 0.0)]
    return pd.DataFrame(rows, columns=["signal_date", "symbol", "weight"])


def run_futures_variant(name, scenario, weights):
    """name: khóa FUTURES_VARIANTS, hoặc spot / spot_matched / btc để so cùng giai đoạn."""
    costs = scenario_costs()[scenario]
    capital = costs["initial_capital_usd"]
    if name in FUTURES_VARIANTS:
        return name, scenario, run_backtest(weights, io.load_prices("crypto_futures"), costs, capital,
                                            market="crypto_futures", funding=io.load_funding(),
                                            leverage=FUTURES_VARIANTS[name][1])
    prices = io.load_benchmark("crypto") if name == "btc" else io.load_prices("crypto_spot")
    return name, scenario, run_backtest(weights, prices, costs, capital, market="crypto_spot",
                                        cash_rate=cash_rate("crypto", prices["date"]))


def futures_study(result):
    """So spot với futures long, long/short, 1x và 2x trên cùng giai đoạn. Trả (bảng, đường vốn) hoặc None."""
    if not io.table_path("crypto_futures").exists() or not io.table_path("funding").exists():
        return None
    futures = io.load_prices("crypto_futures")
    spot = result["weights"]["equal"]
    start = futures["date"].min()
    spot = spot[spot["signal_date"] >= start]
    if spot.empty:
        return None
    settings = {"max_short_gross": load_config("costs")["crypto_futures"]["max_short_gross"],
                "n_short": load_config("strategy")["crypto"]["n_holdings"]}
    features = result["bundle"]["features"]
    weights = {name: futures_weights(spot, features, futures, short, settings)
               for name, (short, _) in FUTURES_VARIANTS.items()}
    weights["spot"] = spot
    weights["spot_matched"] = weights["long_1x"]  # cùng tập coin với futures, giá và phí spot
    weights["btc"] = pd.DataFrame({"signal_date": [spot["signal_date"].min()], "symbol": result["benchmark"],
                                   "weight": 1.0})
    tasks = [(name, scenario, w) for name, w in weights.items() for scenario in ("base", "cost2x")]
    factors = io.load_factors()
    rows, curves = [], {}
    for name, scenario, run in pmap(run_futures_variant, tasks):
        equity = run.equity.set_index("date")["equity"]
        stats = performance(equity, 365, daily_rf(factors, equity.index, 365))
        rows.append({"variant": name, "scenario": scenario, "final_usd": equity.iloc[-1], **stats,
                     "funding_usd": float(run.costs["funding"].sum()),
                     "liquidations": int((run.trades["status"] == "liquidated").sum())})
        if scenario == "base":
            curves[name] = equity
    order = ["btc", "spot", "spot_matched", *FUTURES_VARIANTS]
    table = pd.DataFrame(rows).sort_values(["scenario", "variant"], key=lambda s: s.map(
        {v: i for i, v in enumerate(order)}) if s.name == "variant" else s)
    return table, {name: curves[name] for name in order}
