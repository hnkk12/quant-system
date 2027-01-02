"""Chỉ số hiệu suất (PLAN mục 11). Năm = 252 phiên (stocks) hoặc 365 ngày (crypto)."""
import numpy as np
import pandas as pd


def daily_rf(factors, dates, periods):
    """rf mỗi kỳ theo lịch `dates`. factors.rf là theo phiên (252/năm); đổi sang `periods`/năm."""
    rf = factors.set_index("date")["rf"].sort_index()
    return rf.reindex(rf.index.union(dates)).ffill().reindex(dates).fillna(0) * 252 / periods


def drawdown(equity):
    return equity / equity.cummax() - 1


def performance(equity, periods, rf=None, benchmark=None):
    """equity, benchmark: Series theo ngày; rf: Series lợi suất mỗi kỳ."""
    r = equity.pct_change().dropna()
    excess = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    std = excess.std()
    downside = np.sqrt((excess.clip(upper=0) ** 2).mean())
    worst = -drawdown(equity).min()
    out = {
        "total_return": total, "cagr": cagr, "volatility": r.std() * np.sqrt(periods),
        "sharpe": excess.mean() / std * np.sqrt(periods) if std > 0 else np.nan,
        "sortino": excess.mean() / downside * np.sqrt(periods) if downside > 0 else np.nan,
        "max_drawdown": worst, "calmar": cagr / worst if worst > 0 else np.nan,
    }
    if benchmark is not None:
        active = (r - benchmark.reindex(equity.index).ffill().pct_change().reindex(r.index)).dropna()
        te = active.std() * np.sqrt(periods)
        out["tracking_error"] = te
        out["information_ratio"] = active.mean() * periods / te if te > 0 else np.nan
    return out


def trading(result):
    """Turnover một chiều mỗi năm và tổng chi phí của một BacktestResult."""
    equity = result.equity
    years = (equity["date"].iloc[-1] - equity["date"].iloc[0]).days / 365.25
    if years <= 0:
        return {"turnover": np.nan, "cost_usd": 0.0, "cost_per_year": np.nan}
    average = equity["equity"].mean()
    cost = float(result.trades["cost"].sum())
    return {"turnover": result.trades["notional"].sum() / 2 / average / years, "cost_usd": cost,
            "cost_per_year": cost / average / years}
