import numpy as np

rng = np.random.default_rng(0)
days, names = 2000, 200
ret = 0.02 * rng.standard_normal((days, names))    # lãi hoàn toàn ngẫu nhiên: không có gì để đoán

signal = ret.copy()                                # tín hiệu: lãi của chính ngày t


def backtest(signal, ret, lag, cost=0.0003):
    """Mua 20% điểm cao, bán khống 20% điểm thấp. lag: số ngày từ tín hiệu tới lúc tính lãi."""
    rank = signal.argsort(1).argsort(1) / (names - 1)
    w = np.where(rank >= 0.8, 1.0, np.where(rank <= 0.2, -1.0, 0.0))
    w /= np.abs(w).sum(1, keepdims=True)
    w = np.vstack([np.zeros((lag, names)), w[: days - lag]])
    turnover = np.abs(np.diff(w, axis=0, prepend=0 * w[:1])).sum(1)
    gross = (w * ret).sum(1)
    net = gross - cost * turnover
    sharpe = lambda x: x.mean() / x.std() * 252 ** 0.5
    return round(float(sharpe(gross)), 2), round(float(sharpe(net)), 2)


print("sai, lag 0 (trước phí, sau phí):", backtest(signal, ret, 0))
print("đúng, lag 2 (trước phí, sau phí):", backtest(signal, ret, 2))
