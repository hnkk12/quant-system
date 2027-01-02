"""Chạy các họ B, C, D, E qua ba cửa thời gian (CHUONG_TRINH_QUY.md).

`explore()`: cửa 1, mọi bản trong lưới, ghi sổ Q1. `gate("Q2"|"Q3", tên...)`: chỉ bản đã khóa và được duyệt.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from alpha import multi, multi_ml
from data import io
from data.config import ROOT, data_dir, load_config
from evaluation import stability
from evaluation.metrics import daily_rf
from features.price import signal_dates
from portfolio import vector

from .v2 import load_factors

START = {"Q1": {"default": "1993-01-01", "crypto": "2018-04-30"}}
ETF_ONLY = pd.Timestamp("2007-05-01")  # từ đây mọi tài sản là ETF thật (trừ GC=F đã hết từ 2004)
TOP = 10  # số bản Sharpe cao nhất mỗi họ được chấm đủ tiêu chí ở cửa 1
DELAY = 5
STYLE = {"B": ("sizing",), "C": ("method", "filter"), "D": ("lookbacks",), "E": ("model",)}
FAMILIES = ("B", "C", "D", "E")


def grids():
    return {**multi.grids(), "E": multi_ml.grid()}


def variant_name(family, params):
    return f"{family}-{stability.params_hash(params)}"


class Market:
    """Dữ liệu đã cắt tới ngày cuối của cửa, kèm cách chạy một bản."""

    def __init__(self, gate, family, raw=None, start=None):
        self.gate, self.family = gate, family
        self.kind = "crypto" if family == "D" else "default"
        low, _ = stability.window(gate, self.kind)
        self.start = pd.Timestamp(start or (START["Q1"][self.kind] if low is None else low))
        raw = raw or load_raw(family)
        costs = load_config("costs")
        if family == "D":
            long = stability.clip(raw["spot"], gate, self.kind, "date")
            prices = long.pivot(index="date", columns="symbol", values="adj_close").sort_index()
            rf = daily_rf(raw["factors"], prices.index, 365)
            self.panel = multi.Panel(prices, rf, 365)
            section = costs["crypto_spot"]
            self.signals = self._from_start(prices.index[prices.index.day_of_week == 6])
            cfg = load_config("data")["universe"]["crypto"]
            self.members = {n: multi.crypto_members(long, self.signals, cfg, n) for n in (5, 10, 20)}
            self.bench = pd.DataFrame({"BTCUSDT": [1.0]}, index=self.signals[:1])
        else:
            long = stability.clip(raw["etf"], gate, self.kind, "date")
            prices = long.pivot(index="date", columns="symbol", values="adj_close").sort_index()
            prices = prices[prices["SPY"].notna()]
            rf = daily_rf(raw["factors"], prices.index, 252)
            self.panel = multi.Panel(prices, rf, 252)
            section = costs["stocks"]
            month_ends = signal_dates(prices.index, "M")
            self.signals = self._from_start(month_ends)
            self.history = month_ends
            self.macro = raw["macro"][raw["macro"]["available"] <= prices.index[-1]]
            self.bench = pd.DataFrame({"SPY": 0.6, "IEF": 0.4}, index=self.signals)
        stability.check_dates(self.panel.prices.index, gate, self.kind)
        self.rate = (section["half_spread_bps"] + section["commission_bps"]
                     + section.get("sec_fee_sell_bps", 0) / 2) / 1e4
        self.stress = costs["stress_multiplier"]
        self._scores = {}

    def _from_start(self, days):
        """Ngày tín hiệu từ kỳ cuối cùng trước `start`, để có danh mục ngay đầu đoạn."""
        before = days[days < self.start]
        return days[days >= (before[-1] if len(before) else self.start)]

    def weights(self, params, drop=None):
        if self.family == "D":
            members = self.members[params["top_n"]]
            if drop:
                members = {d: [s for s in names if s != drop] for d, names in members.items()}
            return multi.crypto_weights(self.panel, self.signals, params, members,
                                        load_config("risk")["limits"]["crypto"]["max_weight"])
        removed = set(multi.UNIVERSES[params["universe"]]) | ({drop} if drop else set())
        names = [c for c in self.panel.prices.columns if c not in removed]
        if self.family == "E":
            key = (params["model"], params["universe"])
            if key not in self._scores:
                kept = [c for c in self.panel.prices.columns if c not in multi.UNIVERSES[params["universe"]]]
                panel = multi.Panel(self.panel.prices[kept], self.panel.rf, 252)
                table = multi_ml.samples(panel, self.macro, self.history)
                self._scores[key] = multi_ml.predict(table, params["model"])
            scores = self._scores[key]
            scores = scores[scores["date"].isin(self.signals) & scores["symbol"].isin(names)]
            return multi_ml.weights(scores, self.panel.prices.columns, params)
        panel = multi.Panel(self.panel.prices[names], self.panel.rf, self.panel.periods)
        build = multi.trend_weights if self.family == "B" else multi.parity_weights
        return build(panel, self.signals, params)

    def curve(self, weights, cost=1.0, delay=0, haircut=None, events=None):
        equity, turnover = vector.run(weights, self.panel.prices, self.panel.rf, self.rate * cost, 1 + delay,
                                      haircut, events)
        return equity[equity.index >= self.start], turnover

    def curves(self, weights):
        base, turnover = self.curve(weights)
        return {"base": base, "cost2x": self.curve(weights, cost=self.stress)[0],
                "delay5": self.curve(weights, delay=DELAY)[0]}, turnover

    def drop_names(self, weights):
        """Tài sản để bỏ từng cái; coin: mọi coin từng được giữ."""
        return [s for s in weights.columns if (weights[s] > 0).any()]


def load_raw(family):
    cut = io.holdout_start()
    factors = load_factors()
    if family == "D":
        spot = io.load_prices("crypto_spot")
        return {"spot": spot, "factors": factors}
    folder = data_dir() / "processed" / "multi"
    etf = pd.read_parquet(folder / "prices.parquet", columns=["date", "symbol", "adj_close"])
    macro = pd.read_parquet(folder / "macro.parquet")
    return {"etf": etf[etf["date"] < cut], "macro": macro[macro["available"] < cut], "factors": factors}


def summary(equity, rf, periods):
    r = stability.excess(equity, rf)
    return {"sharpe": stability.sharpe(r, periods), "cagr": stability.cagr(equity),
            "max_drawdown": stability.max_drawdown(equity)}


def score(market, params, grid, base_curves, trial_sharpes, family_returns):
    """Đủ tiêu chí cho một bản; base_curves: {hash: đường vốn gốc} của các bản đã chạy trong cửa."""
    weights = market.weights(params)
    curves, turnover = market.curves(weights)
    bench, _ = market.curves(market.bench)
    near = []
    for other in multi.neighbors(params, grid):
        h = stability.params_hash(other)
        near.append(base_curves[h] if h in base_curves else market.curve(market.weights(other))[0])
    drops = [market.curve(market.weights(params, drop=s))[0] for s in market.drop_names(weights)]
    out = stability.criteria(curves, bench, market.panel.rf, market.panel.periods, near, drops, trial_sharpes,
                             family_returns)
    out["turnover"] = turnover
    out["near_n"] = len(near)
    out["near_median_sharpe"] = float(np.median([summary(e, market.panel.rf, market.panel.periods)["sharpe"]
                                                 for e in near])) if near else np.nan
    return out, curves, bench


def segments(market, equity, bench):
    """Đoạn quỹ thay thế và đoạn ETF thật."""
    out = {}
    for label, early in (("thay_the", True), ("etf", False)):
        for name, curve in (("", equity), ("moc_", bench)):
            piece = curve[(curve.index < ETF_ONLY) == early]
            out[f"{name}sharpe_{label}"] = stability.sharpe(stability.excess(piece, market.panel.rf), 252) \
                if len(piece) > 60 else np.nan
    return out


def pick(table, family):
    """Tối đa 2 bản: nhiều mục m1-m4 nhất rồi Sharpe cao nhất; bản thứ hai phải khác kiểu."""
    t = table[table["passed"].notna()].sort_values(["passed", "sharpe"], ascending=False)
    if t.empty:
        return []
    first = t.iloc[0]
    other = t[[any(p[k] != first["params"][k] for k in STYLE[family]) for p in t["params"]]]
    return [first["name"], *other["name"].head(1)]


def extras(market, params, curves, bench, raw):
    """Phép kiểm thêm: chỉ để hiểu kết quả, không dùng để cứu bản trượt."""
    periods, rf = market.panel.periods, market.panel.rf
    base = curves["base"]
    out = {"bench_cagr": stability.cagr(bench["base"]),
           "cagr_bench_vol": stability.cagr_at_vol(base, bench["base"], rf, periods)}
    if market.family == "D":
        weights = market.weights(params)
        for h in (0.5, 1.0):
            events = []
            equity = market.curve(weights, haircut=h, events=events)[0]
            s = summary(equity, rf, periods)
            out |= {f"sharpe_mat{h:.0%}": s["sharpe"], f"cagr_mat{h:.0%}": s["cagr"],
                    f"dd_mat{h:.0%}": s["max_drawdown"]}
        out["ngung_giao_dich"] = len(set(events))
        out["ds_ngung"] = " ".join(f"{a}:{d:%Y-%m-%d}" for a, d in sorted(set(events)))
    else:  # tỷ trọng trung bình của chính bản đó ở cửa 1, giữ cố định
        first = Market("Q1", market.family, raw)
        w = first.weights(params)
        mean = w.mean()
        static = pd.DataFrame([mean.to_numpy()] * len(market.signals), index=market.signals, columns=mean.index)
        equity = market.curve(static)[0]
        s = summary(equity, rf, periods)
        out |= {"static_sharpe": s["sharpe"], "static_cagr": s["cagr"], "static_drawdown": s["max_drawdown"],
                "beats_static": stability.beats(stability.excess(base, rf), stability.excess(equity, rf), periods),
                "static_weights": " ".join(f"{k}:{v:.3f}" for k, v in mean.items() if v > 0.0005)}
    return out


def explore(families=FAMILIES, out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None,
            grid=None, top=TOP):
    """Cửa 1. Trả {họ: bảng mọi bản}, ghi sổ Q1 và report/quant_q1_<họ>.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for family in families:
        market = Market("Q1", family, raw)
        variants = (grid or grids())[family]
        curves, rows = {}, []
        for params in variants:
            equity, turnover = market.curve(market.weights(params))
            h = stability.params_hash(params)
            curves[h] = equity
            rows.append({"name": variant_name(family, params), "config": h, "params": params,
                         "turnover": turnover, **summary(equity, market.panel.rf, market.panel.periods)})
        table = pd.DataFrame(rows)
        stability.record(experiments, "Q1", "crypto" if family == "D" else "multi",
                         table[["name", "config", "sharpe", "cagr", "max_drawdown"]].to_dict("records"))
        returns = pd.DataFrame({h: stability.excess(e, market.panel.rf) for h, e in curves.items()}).dropna()
        overfit = stability.pbo(returns)["pbo"]
        bench = market.curve(market.bench)[0]
        base = summary(bench, market.panel.rf, market.panel.periods)
        detail = {}
        for k in table.sort_values("sharpe", ascending=False).index[:top]:
            s, full, full_bench = score(market, table.at[k, "params"], variants, curves, table["sharpe"], returns)
            s["passed"] = sum(bool(s[f"m{i}"]) for i in range(1, 5))
            if family != "D":
                s |= segments(market, full["base"], full_bench["base"])
            detail[k] = s
        extra = pd.DataFrame(detail).T.drop(columns=["sharpe", "cagr", "max_drawdown", "turnover"])
        table = table.join(extra).assign(pbo=overfit, bench_sharpe=base["sharpe"], bench_cagr=base["cagr"],
                                         bench_drawdown=base["max_drawdown"])
        table.sort_values("sharpe", ascending=False).to_csv(out_dir / f"quant_q1_{family}.csv", index=False,
                                                            float_format="%.4f")
        table.attrs["picked"] = pick(table, family)
        result[family] = table
    return result


def find(name, grid=None):
    family = name.split("-")[0]
    for params in (grid or grids())[family]:
        if variant_name(family, params) == name:
            return family, params
    raise stability.GateError(f"không có bản {name} trong lưới")


def gate(stage, names, out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None, grid=None,
         locks=None):
    """Cửa 2 hoặc 3: kiểm khóa cho MỌI bản trước khi tính bất cứ gì, chạy, ghi sổ."""
    found = {n: find(n, grid) for n in names}
    for name, (family, params) in found.items():
        stability.window(stage, "crypto" if family == "D" else "default")
        stability.check_lock(stage, name, params, experiments, locks)
    path = Path(out_dir) / f"quant_{stage}.csv"
    for name, (family, params) in found.items():
        market = Market(stage, family, raw)
        variants = (grid or grids())[family]
        old = pd.read_csv(experiments)
        mine = old[old["name"].str.startswith(f"{family}-", na=False)].drop_duplicates(["name", "config"])
        q1_pbo = pd.read_csv(Path(out_dir) / f"quant_q1_{family}.csv")["pbo"].iloc[0]
        s, curves, bench = score(market, params, variants, {}, mine["sharpe"], None)
        s["pbo"] = q1_pbo  # PBO tính trên cả họ ở cửa 1, không chạy thêm bản nào ở cửa này
        s["m5"] = bool(s["dsr"] >= stability.MIN_DSR and q1_pbo < stability.MAX_PBO)
        s["stable"] = all(s[f"m{i}"] for i in range(1, 6))
        s["verdict"] = stability.verdict(s)
        s |= extras(market, params, curves, bench, raw)
        row = pd.DataFrame([{"name": name, "family": family, "params": params, **s}])
        pd.DataFrame(curves | {"bench": bench["base"]}).to_csv(Path(out_dir) / f"quant_{stage}_{name}.csv")
        table = pd.concat([pd.read_csv(path), row], ignore_index=True) if path.exists() else row
        table.to_csv(path, index=False, float_format="%.4f")  # ghi từng bản, trước khi khóa trong sổ
        kind = "crypto" if family == "D" else "multi"
        stability.record(experiments, stage, kind, [{"name": name, "config": stability.params_hash(params),
                                                     **{k: s[k] for k in ("sharpe", "cagr", "max_drawdown")}}])
    return table
