import numpy as np

rng = np.random.default_rng(0)
years = 10
for tried in (1, 20, 100, 465):
    # mỗi bản vô dụng có Sharpe đo được ~ N(0, 1/năm)
    sharpe = rng.standard_normal((5000, tried)) / years ** 0.5
    best = sharpe.max(1)
    lucky = (best * years ** 0.5 > 1.645).mean()   # bản đẹp nhất "có ý nghĩa" ở mức 5%
    print(f"thử {tried:>3} bản: Sharpe đẹp nhất {best.mean():.2f}, tưởng nhầm là thật {lucky:.0%}")
