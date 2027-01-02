"""VaR/CVaR lịch sử, các giai đoạn giảm và cú sốc giá cho một danh mục tỷ trọng cố định."""
import numpy as np
import pandas as pd

START_SLACK = pd.Timedelta(days=10)


def portfolio_returns(weights, returns, asof, window):
    """Lợi nhuận ngày của tỷ trọng hiện tại trên `window` ngày cuối. Mã thiếu số liệu ngày nào góp 0.

    Trả (chuỗi lợi nhuận, tỷ trọng trung bình không có số liệu).
    """
    w = pd.Series(weights, dtype=float)
    r = returns.loc[:pd.Timestamp(asof)].iloc[-window:].reindex(columns=w.index)
    uncovered = float(r.isna().mul(w, axis=1).sum(axis=1).mean())
    return r.fillna(0).mul(w, axis=1).sum(axis=1), uncovered


def var_cvar(returns, level):
    """Số dương = mức lỗ. CVaR: trung bình các khoản lỗ từ VaR trở lên."""
    loss = -pd.Series(returns).dropna().to_numpy()
    if len(loss) == 0:
        return np.nan, np.nan
    var = np.quantile(loss, level)
    return float(var), float(loss[loss >= var].mean())


def period_stress(weights, prices, periods, asof):
    """Mua và giữ tỷ trọng hiện tại qua từng giai đoạn. Phần không phủ được coi như tiền mặt và được nêu.

    Giai đoạn kết thúc sau `asof` thì không tính (kết quả NaN).
    """
    w = pd.Series(weights, dtype=float)
    wide = prices[prices["symbol"].isin(w.index)].pivot(index="date", columns="symbol", values="adj_close")
    rows = []
    for name, (start, end) in periods.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        covered = []
        if end <= pd.Timestamp(asof):
            before = wide.loc[start - START_SLACK:start]
            covered = [s for s in before.columns if before[s].notna().any()]
        missing = sorted(set(w.index) - set(covered))
        ret = drawdown = np.nan
        if covered:
            base = before[covered].ffill().iloc[-1]
            path = wide.loc[start:end, covered].ffill().fillna(base)
            value = 1 + (path / base - 1).mul(w[covered], axis=1).sum(axis=1)
            value = pd.concat([pd.Series([1.0]), value])
            ret = float(value.iloc[-1] - 1)
            drawdown = float((1 - value / value.cummax()).max())
        rows.append((name, ret, drawdown, float(w[missing].sum()), ",".join(missing)))
    return pd.DataFrame(rows, columns=["period", "return", "max_drawdown", "uncovered_weight", "uncovered"])


def shock(weights, size):
    """Mọi mã cùng giảm `size` (ví dụ -0.2): thay đổi giá trị danh mục."""
    return float(pd.Series(weights, dtype=float).sum() * size)
