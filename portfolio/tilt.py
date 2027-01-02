"""V4: chỉ số có nghiêng. Bắt đầu từ tỷ trọng vốn hóa của vũ trụ, nghiêng theo điểm, giới hạn sai số theo dõi.

max mu'a - phạt*|b + a - kỳ trước|, sum(a) = 0, |a| <= trần mã, |tổng a mỗi ngành| <= trần ngành,
sqrt(a'Σa) <= sai số theo dõi mục tiêu; a >= -b (không bán khống). mu = hạng điểm - 0,5.
"""
import cvxpy as cp
import numpy as np
import pandas as pd

from engine.types import CASH, WEIGHT_COLUMNS
from risk.covariance import covariance, daily_returns

TRACKING_ERROR = 0.03
NAME_DEVIATION = 0.02
SECTOR_DEVIATION = 0.05
WINDOW = 252
MIN_OBS = 126


def tilt_once(base, mu, cov, sectors, prev, tracking_error=TRACKING_ERROR, name_dev=NAME_DEVIATION,
              sector_dev=SECTOR_DEVIATION, turnover_penalty=0.01):
    """base: tỷ trọng mốc (tổng 1); mu: điểm; cov: hiệp phương sai năm của các mã được lệch.

    Mã không có trong cov giữ đúng tỷ trọng mốc. Trả tỷ trọng mới, None nếu bộ giải thất bại.
    """
    names = list(cov.index)
    b = base.reindex(names).to_numpy()
    a = cp.Variable(len(names))
    chol = np.linalg.cholesky(cov.to_numpy() + 1e-10 * np.eye(len(names)))
    objective = mu.reindex(names).fillna(0).to_numpy() @ a
    objective -= turnover_penalty * cp.norm1(b + a - prev.reindex(names).fillna(0).to_numpy())
    constraints = [cp.sum(a) == 0, a >= -np.minimum(b, name_dev), a <= name_dev,
                   cp.norm(chol.T @ a, 2) <= tracking_error]
    group = np.array([sectors.get(s, "Unknown") for s in names])
    constraints += [cp.abs(cp.sum(a[np.flatnonzero(group == g)])) <= sector_dev for g in np.unique(group)]
    problem = cp.Problem(cp.Maximize(objective), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    if problem.status not in ("optimal", "optimal_inaccurate") or a.value is None:
        return None
    w = base.copy()
    w.loc[names] = np.clip(b + a.value, 0, None)
    w = w.where(w > 1e-6, 0.0)
    return w / w.sum()


def tilt_weights(scores, caps, prices, sectors, dates, **limits):
    """scores: signal_date, symbol, score; caps: date, symbol, market_cap (mã trong vũ trụ).

    Trả (weights, log). Vũ trụ mốc tại mỗi ngày = mã có vốn hóa; mã không có điểm được mu = 0.
    """
    returns = daily_returns(prices[prices["symbol"].isin(caps["symbol"].unique())])
    by_cap = dict(tuple(caps.dropna(subset=["market_cap"]).groupby("date")))
    by_score = dict(tuple(scores.dropna(subset=["score"]).groupby("signal_date")))
    prev = pd.Series(dtype=float)
    rows, log = [], []
    for date in pd.DatetimeIndex(dates):
        if date not in by_cap or date not in by_score:
            log.append((date, "không có điểm hoặc vốn hóa: toàn tiền mặt"))
            rows.append((date, CASH, 0.0))
            continue
        cap = by_cap[date].set_index("symbol")["market_cap"]
        base = cap / cap.sum()
        rank = by_score[date].set_index("symbol")["score"].rank(pct=True) - 0.5
        cov = covariance(returns, date, sorted(base.index), WINDOW, MIN_OBS) * 252
        w = tilt_once(base, rank, cov, sectors, prev, **limits) if len(cov) else None
        if w is None:
            log.append((date, "không giải được: giữ tỷ trọng mốc"))
            w = base
        prev = w[w > 0]
        rows += [(date, s, float(v)) for s, v in prev.sort_index().items()]
    out = pd.DataFrame(rows, columns=WEIGHT_COLUMNS)
    out["signal_date"] = pd.to_datetime(out["signal_date"]).astype("datetime64[ns]")
    out["symbol"] = out["symbol"].astype("str")
    return out, pd.DataFrame(log, columns=["signal_date", "message"])
