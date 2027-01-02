"""Phân rã hiệu suất: hồi quy Fama-French 5 factor + momentum, và đóng góp theo mã, ngành."""
import numpy as np
import pandas as pd

FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]


def factor_regression(returns, factors, periods=252):
    """returns: lợi suất ngày (Series). Hồi quy lợi suất vượt rf; sai số chuẩn Newey-West.

    Trả (bảng coef, t; dict alpha năm, t_alpha, r2, n). Chỉ dùng ngày có factor.
    """
    f = factors.set_index("date")
    data = pd.concat([returns.rename("r"), f[FACTORS + ["rf"]]], axis=1, join="inner").dropna()
    n = len(data)
    if n < 60:
        raise ValueError(f"chỉ có {n} ngày chung với factor")
    lags = int(4 * (n / 100) ** (2 / 9))
    names = ["alpha", *FACTORS]
    x = np.column_stack([np.ones(n), data[FACTORS].to_numpy()])
    y = (data["r"] - data["rf"]).to_numpy()
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coef
    score = x * residual[:, None]
    meat = score.T @ score
    for lag in range(1, lags + 1):
        cross = score[lag:].T @ score[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    bread = np.linalg.pinv(x.T @ x)
    error = np.sqrt(np.diag(bread @ meat @ bread))
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame({"coef": coef, "t": coef / error}, index=names)
    r2 = 1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return table, {"alpha_year": float(coef[0] * periods), "t_alpha": float(table["t"].iloc[0]), "r2": float(r2),
                   "n": n, "lags": lags}


def contributions(result, sectors=None):
    """Lãi lỗ USD theo mã = giá trị cuối + tiền bán - tiền mua - chi phí. Tổng bằng vốn cuối trừ vốn đầu.

    Chỉ cho spot/stocks. Trả (theo mã, theo ngành hoặc None).
    """
    t = result.trades
    signed = t["notional"].where(t["side"] == "sell", -t["notional"]).groupby(t["symbol"]).sum()
    cost = result.costs.set_index("symbol")[["commission", "tax", "spread", "impact", "funding"]].sum(
        axis=1).groupby(level=0).sum()
    last = result.positions[result.positions["date"] == result.equity["date"].iloc[-1]]
    pnl = signed.add(-cost, fill_value=0).add(last.set_index("symbol")["value"], fill_value=0)
    pnl = pnl.sort_values(ascending=False)
    by_sector = None
    if sectors is not None:
        by_sector = pnl.groupby(np.array([sectors.get(s, "Unknown") for s in pnl.index])).sum()
        by_sector = by_sector.sort_values(ascending=False)
    return pnl, by_sector
