"""M3. Bộ tối ưu có phí và giới hạn rủi ro: bản mua/bán khống trung hòa và bản chỉ mua quanh danh mục 50 công ty lớn."""
import cvxpy as cp
import numpy as np

IC, HORIZON = 0.02, 20                # lãi kỳ vọng 4 tuần = IC * biến động riêng 4 tuần * điểm
BORROW = 0.005                        # phí vay bán khống mỗi năm: giả định
LS = {"vol": 0.06, "gross": 2.0, "name": 0.015, "sector": 0.02, "beta": 0.02, "size": 0.10, "style": 0.30}
LO = {"te": 0.03, "name": 0.02, "sector": 0.03, "beta": 0.03, "cap": 0.10}
DUST = 1e-5


def expected(score, spec):
    return IC * score * np.nan_to_num(spec) * np.sqrt(HORIZON)


def _risk(h, x, f, s):
    v, q = np.linalg.eigh(f)
    root = q * np.sqrt(np.maximum(v, 0))
    return cp.norm(cp.hstack([(x @ root).T @ h, cp.multiply(s, h)]))


def _solve(problem, h, fallback):
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            problem.solve(solver=solver)
        except cp.SolverError:
            continue
        if problem.status in ("optimal", "optimal_inaccurate") and h.value is not None:
            return np.where(np.abs(h.value) < DUST, 0, h.value), problem.status
    return fallback, "failed"


def long_short(score, held, k, x, f, s, names, n_sector, cost, limits=LS):
    """Tỷ trọng mới [mã]. k: mã được giao dịch; mã đang giữ ngoài k bị bán hết. cost: phí một chiều."""
    a = expected(score, s)[k]
    x, s, old = x[k], s[k], held[k]
    h = cp.Variable(k.sum())
    style = {n: i for i, n in enumerate(names)}
    limit = [cp.sum(h) == 0, cp.norm1(h) <= limits["gross"], cp.abs(h) <= limits["name"],
             cp.abs(x[:, 1:1 + n_sector].T @ h) <= limits["sector"],
             _risk(h, x, f, s) <= limits["vol"] / np.sqrt(252)]
    for n, i in style.items():
        if i > n_sector:
            limit.append(cp.abs(x[:, i] @ h) <= limits.get(n, limits["style"]))
    goal = a @ h - cost * cp.norm1(h - old) - BORROW * HORIZON / 252 * cp.sum(cp.neg(h))
    out = np.zeros(len(held))
    out[k], status = _solve(cp.Problem(cp.Maximize(goal), limit), h, np.zeros(k.sum()))
    return out, status


def long_only(score, held, base, k, x, f, s, names, n_sector, cost, limits=LO):
    """Lệch có kiểm soát khỏi `base` (tổng 1). Mã của base ngoài k được chia lại cho phần còn lại."""
    a = expected(score, s)[k]
    b = base[k] / base[k].sum()
    x, s, old = x[k], s[k], held[k]
    h = cp.Variable(k.sum())
    d = h - b
    beta = names.index("beta")
    limit = [cp.sum(h) == 1, h >= 0, h <= np.maximum(limits["cap"], b), cp.abs(d) <= limits["name"],
             cp.abs(x[:, 1:1 + n_sector].T @ d) <= limits["sector"], cp.abs(x[:, beta] @ d) <= limits["beta"],
             _risk(d, x, f, s) <= limits["te"] / np.sqrt(252)]
    out = np.zeros(len(held))
    out[k], status = _solve(cp.Problem(cp.Maximize(a @ h - cost * cp.norm1(h - old)), limit), h, b)
    out = np.maximum(out, 0)
    return out / out.sum(), status
