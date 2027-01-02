import numpy as np
import pandas as pd

r = pd.read_csv("report/methods_N7_curves.csv", index_col=0, parse_dates=True)[["c", "sp500"]]
m = (1 + r).resample("ME").prod() - 1              # gộp ngày thành tháng

# 1. Phần hơn có đáng tin không
d = m["c"] - m["sp500"]
t = d.mean() / (d.std() / len(d) ** 0.5)
print("phần hơn mỗi năm", round(d.mean() * 12, 4), " t =", round(t, 2))

# 2. Hồi quy tự viết: (X'X)^-1 X'y
X = np.column_stack([np.ones(len(m)), m["sp500"]])
y = m["c"].to_numpy()
beta = np.linalg.solve(X.T @ X, X.T @ y)
e = y - X @ beta
s2 = e @ e / (len(y) - 2)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
print("alpha, beta", beta.round(4), " t", (beta / se).round(2))
