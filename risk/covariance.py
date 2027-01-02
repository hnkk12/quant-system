"""Lợi nhuận ngày và hiệp phương sai Ledoit-Wolf, chỉ dùng dữ liệu tới ngày t."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def daily_returns(prices):
    """Ma trận [ngày, mã] lợi nhuận theo adj_close. Ngày thiếu giá và ngày ngay sau đó là NaN."""
    wide = prices.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    return wide.where(wide > 0).pct_change()


def window_returns(returns, asof, symbols, window, min_obs):
    """`window` dòng cuối tính đến `asof`, chỉ giữ mã có ít nhất `min_obs` quan sát."""
    r = returns.loc[:pd.Timestamp(asof)].iloc[-window:]
    r = r[[s for s in symbols if s in r.columns]]
    return r.loc[:, r.notna().sum() >= min_obs]


def covariance(returns, asof, symbols, window, min_obs):
    """Hiệp phương sai NGÀY. Mã thiếu lịch sử bị bỏ khỏi ma trận (không lấp bằng tương lai).

    Ô thiếu còn lại được lấp bằng trung bình các mã trong chính ngày đó.
    """
    r = window_returns(returns, asof, symbols, window, min_obs).dropna(how="all")
    if r.shape[1] == 0 or len(r) < 2:
        return pd.DataFrame(dtype=float)
    day_mean = r.mean(axis=1).to_numpy()[:, None]
    x = np.where(r.isna(), day_mean, r.to_numpy())
    return pd.DataFrame(LedoitWolf().fit(x).covariance_, index=r.columns, columns=r.columns)
