import numpy as np
import pandas as pd

b = pd.read_parquet("data/processed/stocks_v2/benchmark.parquet")
b = b.set_index("date")["adj_close"].sort_index()
v = b[:"2024-12-23"].pct_change() ** 2             # phương sai ước lượng của từng phiên
x = pd.DataFrame({"c": 1.0, "ngày": v, "tuần": v.rolling(5).mean(), "tháng": v.rolling(22).mean()})
y = v.rolling(22).mean().shift(-22)                # phương sai trung bình 22 phiên SAU

data = x.assign(y=y).dropna()
train, test = data[:"2017-11-15"], data["2018":]   # chừa hơn 22 phiên giữa học và chấm
k = ["c", "ngày", "tuần", "tháng"]
coef = np.linalg.lstsq(train[k], train["y"], rcond=None)[0]
har = np.maximum(test[k] @ coef, 1e-8)
old = v.rolling(252).mean().reindex(test.index)    # cách đơn giản: trung bình một năm qua

qlike = lambda real, h: (real / h - np.log(real / h) - 1).mean()
print("hệ số", dict(zip(k, coef.round(6).tolist())))
print("QLIKE  HAR", round(qlike(test["y"], har), 3),
      "  trung bình 252 phiên", round(qlike(test["y"], old), 3))
