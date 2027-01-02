"""Họ G qua các cửa: cùng bộ chấm, cùng luật khóa như vòng 1; số lần thử cộng dồn mọi vòng."""
from pathlib import Path

import numpy as np
import pandas as pd

from alpha import factor
from data.config import ROOT, data_dir, load_config
from evaluation import stability
from portfolio import vector

from .v2 import load_factors

START = {"equity": "1964-07-01", "mixed": "1992-01-01"}  # G4 cần 252 phiên; trái phiếu (VFITX) có từ 10/1991
LOCKS = {"Q2": "KHOA_CUA2_G.md", "Q3": "KHOA_CUA3_G.md"}
DELAY = 5


def load_raw():
    factors = load_factors()
    cut = pd.Timestamp(load_config("data")["holdout"]["start"])
    etf = pd.read_parquet(data_dir() / "processed" / "multi" / "prices.parquet",
                          columns=["date", "symbol", "adj_close"])
    etf = etf[(etf["date"] < cut) & etf["symbol"].isin(["SPY", "IEF"])]
    etf = etf.pivot(index="date", columns="symbol", values="adj_close")
    return {"baskets": factor.load(cut - pd.Timedelta(days=1)), "factors": factors, "etf": etf}


class Market:
    def __init__(self, gate, params, raw):
        self.mixed = params["code"] == "G5"
        low, end = stability.window(gate)
        self.start = pd.Timestamp(low or START["mixed" if self.mixed else "equity"])
        f = raw["factors"].set_index("date")
        market = f["mkt_rf"] + f["rf"]
        etf = raw["etf"]
        r = raw["baskets"].reindex(f.index)
        r["market"] = market
        r["bond"] = etf["IEF"].dropna().pct_change().reindex(f.index)
        r["bench"] = factor.bench_returns(market, etf["SPY"].dropna())
        self.returns = stability.clip(r, gate)
        stability.check_dates(self.returns.index, gate)
        self.rf = f["rf"].reindex(self.returns.index)
        section = load_config("costs")["stocks"]
        self.etf_rate = (section["half_spread_bps"] + section.get("sec_fee_sell_bps", 0) / 2) / 1e4
        self.stress = load_config("costs")["stress_multiplier"]

    def _from_start(self, days):
        before = days[days < self.start]
        return days[days >= (before[-1] if len(before) else self.start)]

    def weights(self, params, drop=None):
        days = self._from_start(factor.signal_days(self.returns.index, params["months"]))
        assets = self.returns.drop(columns="bench")
        return factor.weights(assets, params, days, drop)

    def curve(self, weights, cost=1.0, delay=0):
        prices = factor.index_prices(self.returns.drop(columns="bench"), cost)
        equity, turnover = vector.run(weights, prices, self.rf, factor.TRADE_BPS / 1e4 * cost, 1 + delay)
        return equity[equity.index >= self.start], turnover

    def bench(self, cost=1.0, delay=0):
        prices = (1 + self.returns[["bench", "bond"]].fillna(0)).cumprod()
        if self.mixed:  # 60/40 cân hàng tháng
            days = self._from_start(factor.signal_days(prices.index, 1))
            w = pd.DataFrame({"bench": 0.6, "bond": 0.4}, index=days)
        else:
            w = pd.DataFrame({"bench": [1.0]}, index=self._from_start(factor.signal_days(prices.index, 3))[:1])
        equity = vector.run(w, prices, self.rf, self.etf_rate * cost, 1 + delay)[0]
        return equity[equity.index >= self.start]

    def curves(self, params):
        weights = self.weights(params)
        base, turnover = self.curve(weights)
        curves = {"base": base, "cost2x": self.curve(weights, self.stress)[0],
                  "delay5": self.curve(weights, delay=DELAY)[0]}
        bench = {"base": self.bench(), "cost2x": self.bench(self.stress), "delay5": self.bench(delay=DELAY)}
        return curves, bench, turnover


def score(market, params, trial_sharpes, family):
    curves, bench, turnover = market.curves(params)
    near = [market.curve(market.weights(p))[0] for p in factor.neighbors(params)]
    drops = [market.curve(market.weights(params, drop=d))[0] for d in factor.drop_names(params)]
    s = stability.criteria(curves, bench, market.rf, 252, near, drops, trial_sharpes, family)
    rf = market.rf
    sharpes = [stability.sharpe(stability.excess(e, rf), 252) for e in near]
    s |= {"turnover": turnover, "near_n": len(near), "near_median_sharpe": float(np.median(sharpes)),
          "bench_cagr": stability.cagr(bench["base"]),
          "cagr_bench_vol": stability.cagr_at_vol(curves["base"], bench["base"], rf, 252),
          "start": curves["base"].index[0].date(), "end": curves["base"].index[-1].date()}
    return s, curves, bench


def trial_sharpes(ledger):
    """Sharpe của mọi lần thử đã ghi ở các cửa, mọi họ, mọi vòng (mỗi (cửa, bản) một lần)."""
    old = pd.read_csv(ledger)
    q = old[old["stage"].str.startswith("Q")].drop_duplicates(["stage", "name", "config"])
    return q["sharpe"]


def name_of(code, params):
    return f"{code}-{stability.params_hash(params)}"


def pick(table):
    """Tối đa 2: nhiều mục 1-4 nhất rồi chênh Sharpe so mốc; bản thứ hai phải khác nhóm (thuần cổ phiếu / có trái phiếu)."""
    t = table.assign(over=table["sharpe"] - table["bench_sharpe"]).sort_values(["passed", "over"], ascending=False)
    first = t.iloc[0]
    other = t[t["mixed"] != first["mixed"]]
    return [first["name"], *other["name"].head(1)]


def explore(out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None):
    """Cửa 1: ghi sổ 4 bản trước, rồi chấm (DSR tính cả chúng)."""
    raw = raw or load_raw()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    markets, rows, returns = {}, [], {}
    for code, params in factor.variants().items():
        market = markets[code] = Market("Q1", params, raw)
        equity = market.curve(market.weights(params))[0]
        returns[code] = stability.excess(equity, market.rf)
        rows.append({"name": name_of(code, params), "config": stability.params_hash(params),
                     "sharpe": stability.sharpe(returns[code], 252), "cagr": stability.cagr(equity),
                     "max_drawdown": stability.max_drawdown(equity)})
    stability.record(experiments, "Q1", "factor", rows)
    family = pd.DataFrame(returns).dropna()
    trials = trial_sharpes(experiments)
    table = []
    for code, params in factor.variants().items():
        s, curves, bench = score(markets[code], params, trials, family)
        s["passed"] = sum(bool(s[f"m{i}"]) for i in range(1, 5))
        table.append({"name": name_of(code, params), "code": code, "params": params,
                      "mixed": markets[code].mixed, "n_trials": len(trials),
                      "verdict": stability.verdict(s), **s})
    table = pd.DataFrame(table)
    table.to_csv(out_dir / "quant_q1_G.csv", index=False, float_format="%.4f")
    table.attrs["picked"] = pick(table)
    return table


def find(name):
    for code, params in factor.variants().items():
        if name_of(code, params) == name:
            return code, params
    raise stability.GateError(f"không có bản {name} trong họ G")


def gate(stage, names, out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None, locks=None):
    """Cửa 2, 3: kiểm khóa (file riêng của họ G) cho mọi bản trước khi tính, mỗi bản một lần."""
    found = {n: find(n) for n in names}
    for name, (_, params) in found.items():
        stability.check_lock(stage, name, params, experiments, locks, LOCKS[stage])
    raw = raw or load_raw()
    path = Path(out_dir) / f"quant_{stage}_G.csv"
    q1 = pd.read_csv(Path(out_dir) / "quant_q1_G.csv")
    for name, (code, params) in found.items():
        s, curves, bench = score(Market(stage, params, raw), params, trial_sharpes(experiments), None)
        s["pbo"] = q1["pbo"].iloc[0]  # PBO của họ tính ở cửa 1
        s["m5"] = bool(s["dsr"] >= stability.MIN_DSR and s["pbo"] < stability.MAX_PBO)
        s["stable"] = all(s[f"m{i}"] for i in range(1, 6))
        row = pd.DataFrame([{"name": name, "code": code, "params": params, "verdict": stability.verdict(s), **s}])
        pd.DataFrame(curves | {"bench": bench["base"]}).to_csv(Path(out_dir) / f"quant_{stage}_{name}.csv")
        table = pd.concat([pd.read_csv(path), row], ignore_index=True) if path.exists() else row
        table.to_csv(path, index=False, float_format="%.4f")
        stability.record(experiments, stage, "factor", [{"name": name, "config": stability.params_hash(params),
                                                         **{k: s[k] for k in ("sharpe", "cagr", "max_drawdown")}}])
    return table
