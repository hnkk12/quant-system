import numpy as np

vol = np.array([0.12, 0.22])
corr = np.array([[1, 0.3], [0.3, 1]])
mu = np.array([0.06, 0.12])
cov = np.outer(vol, vol) * corr

one = np.ones(2)
w = np.linalg.solve(cov, one)
w /= w.sum()                                       # danh mục phương sai nhỏ nhất
print("tỷ trọng", w.round(3))
print("dao động", round((w @ cov @ w) ** 0.5, 4), " lãi kỳ vọng", round(w @ mu, 4))
