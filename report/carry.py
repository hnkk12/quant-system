"""Họ H qua cửa 1, 2 (không có cửa 3). Mốc là tiền gửi, tiêu chí riêng đã chốt trong CHUONG_TRINH_QUY.md."""
from pathlib import Path

import numpy as np
import pandas as pd

from alpha import carry
from data import io
from data.config import ROOT, data_dir, load_config
from evaluation import stability

from .v2 import load_factors

START = {"Q1": "2020-01-01", "Q2": "2022-01-01"}  # futures, funding trong bảng từ 01/2020
LOCK = "KHOA_CUA2_H.md"
BLOCK = 30
N_BOOT = 2000


def load_raw():
    cut = io.holdout_start()
    rf = load_factors().set_index("date")["rf"] * 252 / 365
    etf = pd.read_parquet(data_dir() / "processed" / "multi" / "prices.parquet",
                          columns=["date", "symbol", "adj_close"])
    etf = etf[(etf["date"] < cut) & etf["symbol"].isin(["SPY", "IEF"])]
    return {"spot": io.load_prices("crypto_spot"), "futures": io.load_prices("crypto_futures"),
            "funding": io.load_funding(), "rf": rf, "etf": etf.pivot(index="date", columns="symbol",
                                                                    values="adj_close")}


def data_for(gate, raw):
    tables = {k: stability.clip(raw[k], gate, "crypto", "date") for k in ("spot", "futures", "funding")}
    stability.check_dates(tables["futures"]["date"], gate, "crypto")
    return carry.Data(tables["spot"], tables["futures"], tables["funding"], raw["rf"],
                      load_config("data")["universe"]["crypto"])


def excess_ci(r, seed=0):
    """Khoảng 95% của lãi vượt rf mỗi năm (block bootstrap vòng)."""
    x = r.to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (N_BOOT, int(np.ceil(n / BLOCK))))
    index = ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(N_BOOT, -1)[:, :n]
    means = x[index].mean(axis=1) * 365
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def by_year(equity, rf):
    """Lãi vượt rf mỗi năm và khi bỏ năm tốt nhất. rf là mỗi ngày lịch, lấp cả cuối tuần và ngày lễ."""
    daily = rf.reindex(rf.index.union(equity.index)).ffill().reindex(equity.index).fillna(0)
    r = stability.excess(equity, daily)
    years = r.groupby(r.index.year).mean() * 365
    return years, float(r[r.index.year != years.idxmax()].mean() * 365)


def mix_6040(equity, etf):
    """Sharpe của 60/40 và của 90% 60/40 + 10% chiến lược, cân hàng ngày trên phiên chứng khoán."""
    r = etf.dropna().pct_change().dropna()
    base = 0.6 * r["SPY"] + 0.4 * r["IEF"]
    value = equity.reindex(equity.index.union(base.index)).ffill().reindex(base.index)
    strategy = value.pct_change().dropna()
    base = base.reindex(strategy.index)
    return base, 0.9 * base + 0.1 * strategy


def years_to_recover(loss, cagr):
    if loss >= 1 - 1e-9 or cagr <= 0:
        return np.inf
    return float(np.log(1 / (1 - loss)) / np.log(1 + cagr))


def evaluate(gate, params, raw):
    data = data_for(gate, raw)
    runs = {"base": carry.simulate(data, params, START[gate]),
            "cost2x": carry.simulate(data, params, START[gate], cost=2.0),
            "delay1": carry.simulate(data, params, START[gate], delay=1)}
    base = runs["base"]["equity"]
    rf = data.rf
    r = {k: stability.excess(v["equity"], rf) for k, v in runs.items()}
    low, high = excess_ci(r["base"])
    out = {"sharpe": stability.sharpe(r["base"], 365), "cagr": stability.cagr(base),
           "max_drawdown": stability.max_drawdown(base), "excess": float(r["base"].mean() * 365),
           "excess_low": low, "excess_high": high, "excess_cost2x": float(r["cost2x"].mean() * 365),
           "excess_delay1": float(r["delay1"].mean() * 365), "liquidations": runs["base"].attrs["liquidations"]}
    plain, mixed = mix_6040(base, raw["etf"].loc[:base.index[-1]])
    daily_rf = load_rf_on(plain.index, raw)
    out["sharpe_6040"] = stability.sharpe(plain - daily_rf, 252)
    out["sharpe_6040_them10"] = stability.sharpe(mixed - daily_rf, 252)
    share = float(runs["base"]["on_exchange"].mean())
    margin = float(runs["base"]["margin"].mean())
    out |= {"tren_san_tb": share, "tren_san_max": float(runs["base"]["on_exchange"].max()), "ky_quy_tb": margin,
            "nam_bu_mat_ky_quy": years_to_recover(margin, out["cagr"]),
            "nam_bu_mat_tren_san": years_to_recover(min(float(runs["base"]["on_exchange"].max()), 1.0), out["cagr"])}
    out["k1"] = low > 0
    out["k2"] = out["sharpe"] > 1
    out["k3"] = out["max_drawdown"] < 0.10
    out["k4"] = out["excess_cost2x"] > 0 and out["excess_delay1"] > 0
    out["k5"] = out["sharpe_6040_them10"] > out["sharpe_6040"]
    out["passed"] = sum(bool(out[f"k{i}"]) for i in range(1, 6))
    out["verdict"] = "qua" if out["passed"] == 5 else "trượt"
    return out, runs


def load_rf_on(index, raw):
    """rf mỗi phiên chứng khoán (rf trong raw là mỗi ngày lịch)."""
    rf = raw["rf"] * 365 / 252
    return rf.reindex(rf.index.union(index)).ffill().reindex(index).fillna(0)


def name_of(params):
    return f"{params['code']}-{stability.params_hash(params)}"


def explore(out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None):
    """Cửa 1: cả 3 bản; chọn tối đa 2 bản đạt nhiều tiêu chí nhất rồi Sharpe cao nhất."""
    raw = raw or load_raw()
    rows = []
    for params in carry.VARIANTS.values():
        s, runs = evaluate("Q1", params, raw)
        rows.append({"name": name_of(params), "code": params["code"], **s})
        pd.DataFrame({k: v["equity"] for k, v in runs.items()}).to_csv(Path(out_dir) / f"quant_q1_{rows[-1]['name']}.csv")
    table = pd.DataFrame(rows)
    stability.record(experiments, "Q1", "carry",
                     [{"name": r["name"], "config": r["name"].split("-")[1],
                       **{k: r[k] for k in ("sharpe", "cagr", "max_drawdown")}} for r in rows])
    table.to_csv(Path(out_dir) / "quant_q1_H.csv", index=False, float_format="%.4f")
    table.attrs["picked"] = table.sort_values(["passed", "sharpe"], ascending=False)["name"].head(2).tolist()
    return table


def find(name):
    for params in carry.VARIANTS.values():
        if name_of(params) == name:
            return params
    raise stability.GateError(f"không có bản {name} trong họ H")


def gate(stage, names, out_dir=ROOT / "report", experiments=ROOT / "experiments.csv", raw=None, locks=None):
    if stage != "Q2":
        raise stability.GateError("họ H chỉ có cửa 2 (không đủ dữ liệu cho cửa 3)")
    found = {n: find(n) for n in names}
    for name, params in found.items():
        stability.check_lock(stage, name, params, experiments, locks, LOCK)
    raw = raw or load_raw()
    path = Path(out_dir) / "quant_Q2_H.csv"
    for name, params in found.items():
        s, runs = evaluate(stage, params, raw)
        row = pd.DataFrame([{"name": name, "code": params["code"], **s}])
        pd.DataFrame({k: v["equity"] for k, v in runs.items()} | {"on_exchange": runs["base"]["on_exchange"]}).to_csv(
            Path(out_dir) / f"quant_Q2_{name}.csv")
        table = pd.concat([pd.read_csv(path), row], ignore_index=True) if path.exists() else row
        table.to_csv(path, index=False, float_format="%.4f")
        stability.record(experiments, stage, "carry", [{"name": name, "config": stability.params_hash(params),
                                                        **{k: s[k] for k in ("sharpe", "cagr", "max_drawdown")}}])
    return table
