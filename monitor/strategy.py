"""Chiến lược đang chọn (`active_model` trong strategy.yaml) trên dữ liệu mới nhất hoặc trước holdout.

Ba loại: goc (công thức gốc, chọn từng mã), benchmark (giữ mốc), trend (giữ từng mã trong `symbols`
khi trên trung bình `ma_days` ngày, ngược lại phần đó là tiền mặt).
"""
import hashlib
import os
import pickle

import pandas as pd

from alpha import ml, plans
from data import io
from data.config import ROOT, cache_dir, load_config
from engine.types import CASH, WEIGHT_COLUMNS
from features.price import signal_dates
from report import models, pipeline

MARKETS = ("stocks", "crypto")


def spec(market):
    return load_config("strategy")["active_model"][market]


def model_key(market):
    """Tên đủ để biết đổi chiến lược, ví dụ ml:ridge:optimize."""
    s = spec(market)
    parts = [s["name"], s.get("model"), s.get("method"), *s.get("symbols", []), s.get("rebalance")]
    return ":".join(str(p) for p in parts if p)


def describe(market):
    s = spec(market)
    if s["name"] == "ml":
        kind = {"lgbm": "LightGBM", "ridge": "Ridge"}[s["model"]]
        method = {"equal": "chia đều", "inverse_vol": "nghịch đảo biến động", "optimize": "tối ưu"}[s["method"]]
        return f"Mô hình {kind} dự đoán hạng lợi nhuận 3 tháng, học cuốn chiếu; {method}, cân hàng quý"
    if s["name"] == "goc":
        method = {"equal": "chia đều", "inverse_vol": "nghịch đảo biến động", "optimize": "tối ưu"}[s["method"]]
        rule = ("40% đà tăng 12 tháng bỏ tháng gần nhất + 30% chất lượng + 30% định giá, cân lại hàng quý"
                if market == "stocks" else "coin trên trung bình 200 ngày, xếp theo lợi nhuận 6 tháng, cân hàng tháng")
        return f"Công thức gốc ({rule}; {method})"
    if s["name"] == "benchmark":
        return "Giữ mốc (mua và nắm giữ chỉ số, không chọn mã)"
    when = "hàng tuần" if s.get("rebalance") == "weekly" else "hàng tháng"
    return (f"Lọc xu hướng: giữ {', '.join(s['symbols'])} khi trên trung bình {s.get('ma_days', 200)} ngày, "
            f"ngược lại giữ tiền mặt; xét {when}")


def picks_names(market):
    return spec(market)["name"] in ("goc", "ml")


def load(market, latest):
    """latest=True: gồm giá mới nhất (chỉ để xuất danh mục, không tính hiệu suất trên đoạn holdout)."""
    if not latest:
        return pipeline.load(market)
    kw = {"include_holdout": True}
    if market == "stocks":
        return {"prices": io.load_prices("stocks", **kw), "benchmark": io.load_benchmark("stocks", **kw),
                "fundamentals": io.load_fundamentals(**kw), "membership": io.load_membership(),
                "splits": io.load_splits()}
    return {"prices": io.load_prices("crypto_spot", **kw), "benchmark": io.load_benchmark("crypto", **kw)}


def _trend_weights(market, data, symbols, freq):
    """Dùng lại quy tắc S4 (chỉ số) và C1/C2 (coin) của alpha/plans.py, trung bình 200 ngày."""
    prices = data["benchmark"] if market == "stocks" else data["prices"]
    calendar = prices["date"]
    ready = prices[prices["symbol"].isin(symbols)].groupby("symbol")["date"].apply(
        lambda s: s.sort_values().iloc[min(plans.MA_DAYS - 1, len(s) - 1)]).max()
    if freq == "weekly":
        dates = plans.weekly_dates(calendar, max(ready, models.START[market]), 6 if market == "crypto" else 4)
    else:
        dates = signal_dates(calendar, "M", crypto=market == "crypto")
        dates = dates[dates >= max(ready, models.START[market])]
    if market == "stocks":
        return plans.index_filter(prices, dates), prices.assign(volume=1e15)
    return plans.coin_filter(prices, dates, symbols), prices


_cache = {}


def disk_cached(name, market, fn):
    """Kết quả fn() lưu trong cache, tính lại khi dữ liệu, config hoặc code đổi. Chỉ giữ bản mới nhất mỗi tên."""
    h = hashlib.sha1(pipeline.cache_key(market).encode())
    paths = [io.table_path("factors"), ROOT / "report" / "models.py"]
    for folder in ("engine", "evaluation", "monitor", "portfolio"):
        paths += sorted((ROOT / folder).glob("*.py"))
    for path in paths:
        if path.exists():
            h.update(path.read_bytes())
    path = cache_dir() / "watch" / f"{name}_{market}_{h.hexdigest()[:16]}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    result = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(temp, "wb") as f:
        pickle.dump(result, f)
    os.replace(temp, path)
    for old in path.parent.glob(f"{name}_{market}_{'?' * 16}.pkl"):
        if old != path:
            old.unlink(missing_ok=True)
    return result


def _bundle(market, data, latest):
    if not latest:
        return pipeline.cached_features(market, data)
    key = (market, len(data["prices"]))
    if key not in _cache:
        _cache[key] = disk_cached("features", market, lambda: pipeline.build_features(market, data))
    return _cache[key]


def ml_scores(data, bundle, kind, latest):
    """(bảng điểm walk-forward, bảng chọn tham số). latest=False dùng đúng kết quả của `run.py models`."""
    cfg = load_config("strategy")["ml"]
    held = data["prices"]
    held = held[held["symbol"].isin(bundle["features"]["symbol"].unique())][["date", "symbol", "adj_close"]]
    h = hashlib.sha1(f"{pipeline.cache_key('stocks')} {kind} {latest}".encode())
    h.update((ROOT / "alpha" / "ml.py").read_bytes())
    path = cache_dir() / "ml" / f"{kind}_{h.hexdigest()[:16]}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    grid = [g for g in ml.param_grid() if g[0] == kind]
    out = ml.walk_forward(bundle["features"], held, cfg, grid=grid, mapper=pipeline.pmap, start=cfg["start"])
    choices = out["choices"].assign(params_dict=[grid[n][1] for n in out["choices"]["set"]])
    result = (out[f"scores_{kind}"], choices)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


def build(market, data, latest):
    """dict: weights (mọi ngày tín hiệu), prices (cho engine), bundle (chỉ loại goc)."""
    s = spec(market)
    if s["name"] == "goc":
        bundle = _bundle(market, data, latest)
        weights, _ = pipeline.strategy_weights(market, s["method"], data, bundle)
        return {"weights": weights, "prices": data["prices"], "bundle": bundle}
    if s["name"] == "ml":
        bundle = _bundle(market, data, latest)
        scores, choices = ml_scores(data, bundle, s["model"], latest)
        weights = disk_cached(f"weights{int(latest)}", market,
                              lambda: models.formula_weights(scores, data, bundle, s["method"]))
        return {"weights": weights, "prices": data["prices"], "bundle": {**bundle, "scores": scores},
                "choices": choices}
    if s["name"] == "benchmark":
        name = data["benchmark"]["symbol"].iloc[0]
        first = data["benchmark"]["date"].min()
        weights = pd.DataFrame([(first, name, 1.0)], columns=WEIGHT_COLUMNS)
        prices = data["benchmark"].assign(volume=1e15) if market == "stocks" else data["prices"]
    elif s["name"] == "trend":
        weights, prices = _trend_weights(market, data, s["symbols"], s.get("rebalance", "monthly"))
    else:
        raise ValueError(f"active_model.{market}.name lạ: {s['name']}")
    return {"weights": weights, "prices": prices, "bundle": None}


def reference_bundle(market, data):
    """Đặc trưng và điểm công thức gốc trên dữ liệu mới nhất, để liệt kê mã kể cả khi chiến lược không chọn mã."""
    return _bundle(market, data, True)


def current(weights):
    """(ngày tín hiệu mới nhất, {mã: tỷ trọng}); tiền mặt không nằm trong dict."""
    day = weights["signal_date"].max()
    g = weights[(weights["signal_date"] == day) & (weights["symbol"] != CASH) & (weights["weight"] > 0)]
    return pd.Timestamp(day), dict(zip(g["symbol"], g["weight"]))


def backtest_summary(market):
    return disk_cached("summary", market, lambda: _backtest_summary(market))


def _backtest_summary(market):
    """Chiến lược đang chọn so mốc trên dữ liệu TRƯỚC holdout: {kịch bản: (chỉ số, chỉ số mốc)}, khoảng ngày."""
    from evaluation.metrics import daily_rf, performance

    data = load(market, latest=False)
    built = build(market, data, latest=False)
    weights, prices = built["weights"], built["prices"]
    start = weights["signal_date"].min()
    bench_name = data["benchmark"]["symbol"].iloc[0]
    bench_weights = pd.DataFrame([(start, bench_name, 1.0)], columns=WEIGHT_COLUMNS)
    costs = {k: v for k, v in pipeline.scenario_costs().items() if k in ("base", "cost2x")}
    bench_prices = data["benchmark"].assign(volume=1e15) if market == "stocks" else data["prices"]
    mine = pipeline.evaluate(market, weights, prices, scenarios=costs)
    ref = pipeline.evaluate(market, bench_weights, bench_prices, scenarios=costs)
    periods, factors = pipeline.PERIODS[market], io.load_factors()
    out, span = {}, None
    for name in costs:
        stats = []
        for run in (mine[name], ref[name]):
            equity = run.equity.set_index("date")["equity"]
            equity = equity[equity.index >= start]
            stats.append(performance(equity, periods, daily_rf(factors, equity.index, periods)))
            span = (equity.index[0], equity.index[-1])
        out[name] = tuple(stats)
    return out, span, bench_name
