"""Tối ưu tỷ trọng bằng cvxpy trên danh sách mã đã chọn."""
import cvxpy as cp
import numpy as np
import pandas as pd


def optimize_weights(mu, cov, prev, *, max_weight, total, exact_total, sectors=None, max_sector=None,
                     beta=None, beta_range=None, max_vol=None, risk_aversion=5.0, turnover_penalty=0.01):
    """max mu'w - risk_aversion * w'Σw - turnover_penalty * |w - prev|.

    mu, prev, beta: Series theo mã; cov: hiệp phương sai NĂM. Trả None nếu không khả thi.
    """
    names = list(mu.index)
    w = cp.Variable(len(names), nonneg=True)
    sigma = cp.psd_wrap(cov.loc[names, names].to_numpy())
    risk = cp.quad_form(w, sigma)
    objective = mu.to_numpy() @ w - risk_aversion * risk
    objective -= turnover_penalty * cp.norm1(w - prev.reindex(names).fillna(0).to_numpy())
    constraints = [w <= max_weight, cp.sum(w) == total if exact_total else cp.sum(w) <= total]
    if sectors is not None:
        group = np.array([sectors.get(s, "Unknown") for s in names])
        constraints += [cp.sum(w[np.flatnonzero(group == g)]) <= max_sector for g in np.unique(group)]
    if beta_range is not None:
        b = beta.reindex(names).to_numpy()
        constraints += [b @ w >= beta_range[0], b @ w <= beta_range[1]]
    if max_vol is not None:
        constraints.append(risk <= max_vol ** 2)
    problem = cp.Problem(cp.Maximize(objective), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    out = pd.Series(w.value, index=names)
    return out.where(out > 1e-6, 0.0).clip(upper=max_weight)
