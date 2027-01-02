"""Thống kê, phân rã, phơi nhiễm và stress test cho báo cáo."""
import hashlib

import numpy as np
import pandas as pd

from data import io
from data.config import ROOT, data_dir, load_config
from engine.futures import perp_stats
from evaluation.attribution import contributions, factor_regression
from evaluation.statistics import bootstrap_sharpe, deflated_sharpe, log_trials, pbo
from portfolio.construct import METHODS
from risk.covariance import daily_returns
from risk.exposures import betas, exposures
from risk.limits import check_limits
from risk.stress import period_stress, portfolio_returns, shock, var_cvar

from .pipeline import PERIODS

BLOCK = {"stocks": 21, "crypto": 30}


def _config_key(method):
    strategy = load_config("strategy")
    used = {k: strategy[k] for k in ("stocks", "crypto", "preprocess", "portfolio")}
    h = hashlib.sha1(f"{method} {used} {load_config('risk')} cash=rf".encode())
    return h.hexdigest()[:10]


def _returns(result, method):
    return result["runs"][(method, "base")].equity.set_index("date")["ret"].iloc[1:]


def statistics(market, result, experiments):
    """Ghi các lần thử, rồi bootstrap, Deflated Sharpe và PBO cho ba cách xây danh mục."""
    table = result["table"].query("scenario == 'base'").set_index("method")
    trials = log_trials(experiments, [
        {"stage": "baseline", "market": market, "name": m, "config": _config_key(m),
         "sharpe": table.loc[m, "sharpe"], "cagr": table.loc[m, "cagr"],
         "max_drawdown": table.loc[m, "max_drawdown"]} for m in METHODS])
    trials = trials[trials["market"] == market]
    periods = PERIODS[market]
    bench = _returns(result, "benchmark")
    rows = []
    for method in METHODS:
        r = _returns(result, method)
        boot = bootstrap_sharpe(r, periods, bench, block=BLOCK[market])
        dsr = deflated_sharpe(r, trials["sharpe"], periods)
        rows.append({"method": method, "sharpe_raw": boot["sharpe"], "low": boot["low"], "high": boot["high"],
                     "diff": boot["diff"], "diff_low": boot["diff_low"], "diff_high": boot["diff_high"],
                     "dsr": dsr["dsr"]})
    overfit = pbo(pd.concat([_returns(result, m) for m in METHODS], axis=1, keys=METHODS))
    return pd.DataFrame(rows), overfit, len(trials)


def decomposition(result):
    """Stocks: hồi quy factor cho mọi đường; đóng góp theo mã, ngành của cách chia đều."""
    factors = io.load_factors()
    rows = []
    for method in ["benchmark", *METHODS, "all_members"]:
        coefs, info = factor_regression(_returns(result, method), factors)
        row = {"method": method, "alpha_year": info["alpha_year"], "t_alpha": info["t_alpha"], "r2": info["r2"]}
        row |= {name: coefs.loc[name, "coef"] for name in coefs.index if name != "alpha"}
        rows.append(row)
    by_symbol, by_sector = contributions(result["runs"][("equal", "base")], result["bundle"]["sectors"])
    return pd.DataFrame(rows), by_symbol, by_sector


def risk_profile(market, result, data):
    """Danh mục đích mới nhất trước holdout của từng cách."""
    cfg = load_config("risk")
    stocks = market == "stocks"
    sectors = result["bundle"]["sectors"]
    features = result["bundle"]["features"]
    feature_columns = ["mom_12_1", "ep", "log_market_cap"] if stocks else ["mom_6", "vol"]
    held = {s for m in METHODS for s in result["weights"][m]["symbol"]}
    prices = data["prices"][data["prices"]["symbol"].isin(held)]
    returns = daily_returns(prices)
    bench = data["benchmark"].set_index("date")["adj_close"].sort_index().pct_change()
    window = cfg["var"]["window_days"]
    asof = max(result["weights"][METHODS[0]]["signal_date"])
    beta_window = cfg["covariance"]["window_days"][market]
    beta = betas(returns, bench, asof, list(returns.columns), beta_window, beta_window // 2)
    out = {"asof": asof, "methods": {}}
    for method in METHODS:
        w = result["weights"][method]
        w = w[(w["signal_date"] == asof) & (w["weight"] > 0)].set_index("symbol")["weight"]
        e = exposures(w, asof, beta, sectors, features[["date", "symbol", *feature_columns]])
        series, uncovered = portfolio_returns(w, returns, asof, window)
        var, cvar = var_cvar(series, cfg["var"]["level"])
        limits = check_limits(w, "stocks" if stocks else "crypto_spot", cfg["limits"], sectors,
                              beta.reindex(w.index).fillna(1.0) if stocks else None)
        equity = result["runs"][(method, "base")].equity.set_index("date")["equity"]
        strategy_var = var_cvar(equity.pct_change(), cfg["var"]["level"])
        periods = []
        for name, (start, end) in cfg["stress"]["periods"].items():
            part = equity.loc[pd.Timestamp(start):pd.Timestamp(end)]
            if len(part) > 1:
                periods.append({"period": name, "return": part.iloc[-1] / part.iloc[0] - 1,
                                "max_drawdown": float((1 - part / part.cummax()).max())})
        out["methods"][method] = {
            "weights": w, "exposures": e, "var": var, "cvar": cvar, "uncovered": uncovered,
            "strategy_var": strategy_var, "violations": limits,
            "stress": period_stress(w, prices, cfg["stress"]["periods"], asof),
            "history_stress": pd.DataFrame(periods),
            "shock": shock(w, cfg["stress"]["shock"]["stocks" if stocks else "crypto"])}
    return out


def stock_perps():
    """Funding và độ lệch giá của stock perpetual so với cổ phiếu (số liệu thị trường, không phải hiệu suất).

    Toàn bộ lịch sử nằm sau mốc holdout nên đọc với include_holdout=True. None nếu chưa có dữ liệu.
    """
    path = data_dir() / "processed" / "crypto" / "stock_perps.csv"
    if not path.exists() or not io.table_path("stock_perps").exists():
        return None
    mapping = pd.read_csv(path)
    perps = io.read_table("stock_perps", include_holdout=True)
    stats = perp_stats(perps, io.read_table("stock_perps_funding", include_holdout=True),
                       io.load_prices("stocks", include_holdout=True, symbols=sorted(set(mapping["stock"]))),
                       dict(zip(mapping["symbol"], mapping["stock"])))
    return {"table": stats, "start": perps["date"].min(), "end": perps["date"].max()} if len(stats) else None
