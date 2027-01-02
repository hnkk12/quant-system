"""Họ I qua ba cửa (2007-2015, 2016-2019, 2020-23/12/2024). Phải hơn cả S&P 500 lẫn chia đều cả vũ trụ."""
import hashlib
import pickle
from pathlib import Path

import pandas as pd

from alpha import events, plans
from data.config import ROOT, cache_dir, data_dir
from evaluation import stability
from evaluation.attribution import contributions
from evaluation.metrics import daily_rf

from . import pipeline
from .factor import trial_sharpes
from .models import buy_once
from .v2 import load, load_factors, v2_dir

LOCKS = {"Q2": "KHOA_CUA2_I.md", "Q3": "KHOA_CUA3_I.md"}
MARKET = "events"
DELAY = 5
TOP_DROP = 5  # mục 4: bỏ từng mã trong số 5 mã lãi nhất


def load_raw():
    data = load()
    cut = pd.Timestamp("2024-12-24")
    for name, column in (("eps", "filed"), ("announcements", "filed")):
        t = pd.read_parquet(v2_dir() / f"{name}.parquet")
        data[name] = t[t[column] < cut].reset_index(drop=True)
    data["factors"] = load_factors()
    return data


def features_for(gate, raw, cache=False):
    """Bảng đặc trưng hàng tuần tới cuối cửa."""
    _, end = stability.window(gate, MARKET)
    path = None
    if cache:
        h = hashlib.sha1(f"{gate} {sorted((p.name, p.stat().st_size) for p in v2_dir().glob('*.parquet'))}".encode())
        h.update((ROOT / "alpha" / "events.py").read_bytes())
        path = cache_dir() / "v2" / f"events_{h.hexdigest()[:16]}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
    prices = stability.clip(raw["prices"], gate, MARKET, "date")
    benchmark = stability.clip(raw["benchmark"], gate, MARKET, "date")
    start, _ = stability.window(gate, MARKET)
    dates = events.fridays(pd.DatetimeIndex(benchmark["date"]))
    dates = dates[dates >= start - pd.Timedelta(days=10)]
    out = events.table(raw["membership"], prices, benchmark, raw["splits"], raw["eps"][raw["eps"]["filed"] <= end],
                       raw["announcements"][raw["announcements"]["filed"] <= end], dates)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(out, f)
    return out


class Market:
    def __init__(self, gate, raw, cache=False):
        self.start, _ = stability.window(gate, MARKET)
        self.prices = stability.clip(raw["prices"], gate, MARKET, "date")
        self.index = stability.clip(raw["benchmark"], gate, MARKET, "date").assign(volume=1e15)
        stability.check_dates(self.prices["date"], gate, MARKET)
        self.features = features_for(gate, raw, cache)
        self.calendar = pd.DatetimeIndex(self.index["date"]).sort_values()
        self.rf = daily_rf(raw["factors"], self.calendar, 252)
        self.costs = pipeline.scenario_costs()
        self.costs["gross"] = pipeline.scale_costs(self.costs["base"], 0)  # chỉ để báo lãi trước phí

    def run(self, weights, scenario="base", delay=0, index=False):
        """(đường vốn từ ngày đầu cửa, BacktestResult)."""
        if delay:  # tín hiệu cuối đoạn, trễ xong đã hết lịch: bỏ, không dồn vào một ngày
            weights = weights[weights["signal_date"] <= self.calendar[-1 - delay]]
            weights = plans.shift_dates(weights, self.calendar, delay)
        cost = self.costs[scenario]
        result = pipeline.run_backtest(weights, self.index if index else self.prices, cost,
                                       cost["initial_capital_usd"], market="stocks", cash_rate=self.rf)
        equity = result.equity.set_index("date")["equity"]
        return equity[equity.index >= self.start], result

    def curves(self, weights, index=False):
        base, result = self.run(weights, index=index)
        return {"base": base, "cost2x": self.run(weights, "cost2x", index=index)[0],
                "delay5": self.run(weights, delay=DELAY, index=index)[0]}, result

    def benches(self):
        first = self.features["date"].min()
        month_ends = self.features.groupby(self.features["date"].dt.to_period("M"))["date"].max()
        dates = sorted(set(month_ends) | {first})
        return {"sp500": self.curves(buy_once(first, self.index["symbol"].iloc[0]), index=True)[0],
                "vu_tru": self.curves(events.equal_universe(self.features, dates))[0]}


def score(market, params, benches, trials, family):
    weights = events.weights(market.features, params)
    curves, result = market.curves(weights)
    gross = market.run(weights, "gross")[0]
    near = [market.run(events.weights(market.features, p))[0] for p in events.neighbors(params)]
    top = contributions(result)[0].index[:TOP_DROP]
    drops = [market.run(events.weights(market.features, params, drop=(s,)))[0] for s in top]
    out = {}
    for name, bench in benches.items():
        s = stability.criteria(curves, bench, market.rf, 252, near, drops, trials, family)
        out[name] = s
    s = dict(out["sp500"])
    for i in range(1, 6):
        s[f"m{i}"] = bool(out["sp500"][f"m{i}"] and out["vu_tru"][f"m{i}"])
    s |= {f"vu_tru_{k}": out["vu_tru"][k] for k in ("bench_sharpe", "bench_drawdown", "rolling", "diff", "diff_low",
                                                     "diff_high")}
    years = (result.equity["date"].iloc[-1] - result.equity["date"].iloc[0]).days / 365.25
    s["turnover"] = float(result.trades["notional"].sum() / 2 / result.equity["equity"].mean() / years)
    s["cagr_truoc_phi"] = stability.cagr(gross)
    s["cagr_bench_vol"] = stability.cagr_at_vol(curves["base"], benches["sp500"]["base"], market.rf, 252)
    s["bench_cagr"] = stability.cagr(benches["sp500"]["base"])
    s["uncertain"] = bool(min(out["sp500"]["diff_low"], out["vu_tru"]["diff_low"]) <= 0)
    s["stable"] = all(s[f"m{i}"] for i in range(1, 6))
    s["passed"] = sum(bool(s[f"m{i}"]) for i in range(1, 5))
    s["verdict"] = stability.verdict(s)
    return s, curves


def name_of(params):
    return f"{params['code']}-{stability.params_hash(params)}"


def explore(out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None):
    """Cửa 1 (chỉ để tìm lỗi: dữ liệu thiếu mã rời sàn)."""
    real = raw is None
    raw = raw or load_raw()
    market = Market("Q1", raw, cache=real)
    returns = {c: stability.excess(market.run(events.weights(market.features, p))[0], market.rf)
               for c, p in events.VARIANTS.items()}
    family = pd.DataFrame(returns).dropna()
    rows = []
    for code, params in events.VARIANTS.items():
        e = market.run(events.weights(market.features, params))[0]
        rows.append({"name": name_of(params), "config": stability.params_hash(params),
                     "sharpe": stability.sharpe(returns[code], 252), "cagr": stability.cagr(e),
                     "max_drawdown": stability.max_drawdown(e)})
    stability.record(experiments, "Q1", MARKET, rows)
    benches = market.benches()
    trials = trial_sharpes(experiments)
    table = pd.DataFrame([{"name": name_of(p), "code": c, "n_trials": len(trials),
                           **score(market, p, benches, trials, family)[0]} for c, p in events.VARIANTS.items()])
    table.to_csv(Path(out_dir) / "quant_q1_I.csv", index=False, float_format="%.4f")
    return table


def find(name):
    for params in events.VARIANTS.values():
        if name_of(params) == name:
            return params
    raise stability.GateError(f"không có bản {name} trong họ I")


def gate(stage, names, out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None, locks=None):
    found = {n: find(n) for n in names}
    for name, params in found.items():
        stability.check_lock(stage, name, params, experiments, locks, LOCKS[stage])
    real = raw is None
    raw = raw or load_raw()
    market = Market(stage, raw, cache=real)
    benches = market.benches()
    q1 = pd.read_csv(Path(out_dir) / "quant_q1_I.csv")
    path = Path(out_dir) / f"quant_{stage}_I.csv"
    for name, params in found.items():
        s, curves = score(market, params, benches, trial_sharpes(experiments), None)
        s["pbo"] = q1["pbo"].iloc[0]
        s["m5"] = bool(s["dsr"] >= stability.MIN_DSR and s["pbo"] < stability.MAX_PBO)
        s["stable"] = all(s[f"m{i}"] for i in range(1, 6))
        s["verdict"] = stability.verdict(s)
        row = pd.DataFrame([{"name": name, "code": params["code"], **s}])
        frame = curves | {k: v["base"] for k, v in benches.items()}
        pd.DataFrame(frame).to_csv(Path(out_dir) / f"quant_{stage}_{name}.csv")
        table = pd.concat([pd.read_csv(path), row], ignore_index=True) if path.exists() else row
        table.to_csv(path, index=False, float_format="%.4f")
        stability.record(experiments, stage, MARKET, [{"name": name, "config": stability.params_hash(params),
                                                       **{k: s[k] for k in ("sharpe", "cagr", "max_drawdown")}}])
    return table
