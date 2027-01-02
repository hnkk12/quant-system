import numpy as np
import pandas as pd

x = pd.read_csv("report/methods_N7_curves.csv", index_col=0)[["c", "sp500"]].to_numpy()
n, block = len(x), 21                              # khối 21 phiên, khoảng một tháng
rng = np.random.default_rng(0)
sharpe = lambda v: v.mean(0) / v.std(0) * 252 ** 0.5

gap = []
for _ in range(4000):
    start = rng.integers(0, n, n // block + 1)
    i = ((start[:, None] + np.arange(block)) % n).ravel()[:n]
    s = sharpe(x[i])                               # lấy CÙNG ngày cho hai chuỗi để giữ tương quan
    gap.append(s[0] - s[1])

low, high = np.quantile(gap, [0.025, 0.975]).round(2)
print("chênh Sharpe", round(np.subtract(*sharpe(x)), 3), " khoảng 95% từ", low, "tới", high)
