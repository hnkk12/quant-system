"""Đặc trưng tài chính point-in-time: tại ngày t chỉ dùng hồ sơ `filed < t`."""
import numpy as np
import pandas as pd

from data.schema import FUNDAMENTAL_FLOW, FUNDAMENTAL_STOCK

from .price import row_at, wide

STALE = pd.Timedelta(days=200)  # giả định: số liệu có kỳ kết thúc cũ hơn thì coi là thiếu
COLUMNS = ["date", "symbol", "roe", "fcf_margin", "gross_margin", "op_margin", "net_margin", "ep", "bp",
           "rev_growth", "accruals", "market_cap", "log_market_cap", "bad_mcap"]
# Chốt chặn lỗi đơn vị số cổ phiếu (giả định, đặt cho thành viên S&P 500)
MCAP_BOUNDS = (5e8, 1e13)
MAX_SHARES_JUMP = 20.0  # so với trung vị các hồ sơ đã nộp trước ngày t, cùng đơn vị sau tách


def split_factor(splits, symbols, dates):
    """Π ratio của các lần tách SAU từng ngày: đổi giá đã điều chỉnh về đơn vị cổ phiếu tại ngày đó."""
    out = np.ones(len(symbols))
    if len(splits) == 0 or len(out) == 0:
        return out
    ordered = splits.sort_values("date", kind="stable")
    names = pd.Index(ordered["symbol"].unique())
    codes = names.get_indexer(pd.Index(np.asarray(symbols, dtype=object)))
    asof = np.asarray(dates, dtype="datetime64[ns]")
    for code, day, ratio in zip(names.get_indexer(ordered["symbol"]),
                                ordered["date"].to_numpy(dtype="datetime64[ns]"), ordered["ratio"].to_numpy()):
        out[(codes == code) & (asof < day)] *= ratio
    return out


class _Filings:
    """Hồ sơ sắp sẵn theo (mã, trường, kỳ) để cắt theo ngày nộp mà không phải sắp lại."""

    def __init__(self, fundamentals):
        f = fundamentals.sort_values(["symbol", "field", "period_end"], kind="stable")
        self.symbol_code, self.symbols = pd.factorize(f["symbol"], sort=True)
        self.field_code, self.fields = pd.factorize(f["field"], sort=True)
        self.key = self.symbol_code * len(self.fields) + self.field_code
        self.period_end = f["period_end"].to_numpy()
        self.filed = f["filed"].to_numpy()
        self.value = f["value"].to_numpy()
        self.is_flow = np.isin(np.asarray(self.fields)[self.field_code], FUNDAMENTAL_FLOW)

    def frame(self, mask):
        return pd.DataFrame({"key": self.key[mask], "period_end": self.period_end[mask], "value": self.value[mask]})


def _from_end(key):
    """Vị trí đếm từ cuối trong mỗi nhóm khóa liền nhau (0 = mới nhất)."""
    if len(key) == 0:
        return np.zeros(0, dtype=int)
    ends = np.r_[np.flatnonzero(key[1:] != key[:-1]), len(key) - 1]
    return np.repeat(ends, np.diff(np.r_[-1, ends])) - np.arange(len(key))


def _four_quarters(rows):
    """rows: tối đa 4 dòng mỗi khóa. Trả tổng 4 quý liên tiếp và ngày đầu, cuối."""
    g = rows.groupby("key")
    stats = g.agg(count=("value", "size"), first=("period_end", "min"), last=("period_end", "max"),
                  sum=("value", "sum"))
    span = (stats["last"] - stats["first"]).dt.days
    return stats[(stats["count"] == 4) & span.between(240, 300)]


def _at(filings, date):
    """Bảng theo symbol: tổng 4 quý (field), 4 quý trước đó (field_prev), số tại thời điểm."""
    known = filings.filed < np.datetime64(date)
    flow = filings.frame(known & filings.is_flow)
    position = _from_end(flow["key"].to_numpy())
    last = _four_quarters(flow[position < 4])
    last = last[last["last"] >= date - STALE]
    prev = _four_quarters(flow[(position >= 4) & (position < 8)])
    prev = prev[((last["first"].reindex(prev.index) - prev["last"]).dt.days).between(60, 130)]

    point = filings.frame(known & ~filings.is_flow)
    point = point[_from_end(point["key"].to_numpy()) == 0]
    point = point[point["period_end"] >= date - STALE].set_index("key")

    def wide_table(series, suffix=""):
        key = series.index.to_numpy()
        index = pd.MultiIndex.from_arrays([filings.symbols[key // len(filings.fields)],
                                           filings.fields[key % len(filings.fields)]], names=["symbol", "field"])
        return pd.Series(series.to_numpy(), index=index).unstack().add_suffix(suffix)

    table = pd.concat([wide_table(last["sum"]), wide_table(prev["sum"], "_prev"), wide_table(point["value"])],
                      axis=1).sort_index()
    columns = [*FUNDAMENTAL_FLOW, "revenue_prev", *FUNDAMENTAL_STOCK]
    shares_end = wide_table(point["period_end"]).get("shares_outstanding")
    return table.reindex(columns=columns), shares_end


def _share_history(fundamentals, splits):
    """Số cổ phiếu quy về đơn vị hiện tại, theo ngày nộp."""
    f = fundamentals[fundamentals["field"] == "shares_outstanding"]
    return pd.DataFrame({"symbol": f["symbol"].to_numpy(), "filed": f["filed"].to_numpy(),
                         "shares": f["value"].to_numpy() * split_factor(splits, f["symbol"], f["period_end"])})


def fundamental_features(fundamentals, prices, splits, dates, mcap_bounds=MCAP_BOUNDS):
    """date, symbol, các tỷ số và vốn hóa. Vốn hóa = close(t) * cổ phiếu * Π ratio(date > period_end)."""
    close = wide(prices, "close")
    frames = []
    filings = _Filings(fundamentals)
    history = _share_history(fundamentals, splits)
    for date in pd.DatetimeIndex(dates):
        i = row_at(close.index, date)
        if i < 0:
            continue
        table, shares_end = _at(filings, date)
        if table.empty:
            continue
        price = close.iloc[i].reindex(table.index)
        factor = np.ones(len(table))
        if shares_end is not None:
            ends = shares_end.reindex(table.index)
            factor = split_factor(splits, table.index, ends.fillna(date))
        mcap = price * table["shares_outstanding"] * factor
        mcap = mcap.where(mcap > 0)
        bad = pd.Series(False, index=table.index)
        if mcap_bounds:
            median = history[history["filed"] < date].groupby("symbol")["shares"].median()
            jump = table["shares_outstanding"] * factor / median.reindex(table.index)
            bad = mcap.notna() & (~mcap.between(*mcap_bounds)
                                  | (jump > MAX_SHARES_JUMP) | (jump < 1 / MAX_SHARES_JUMP))
            mcap = mcap.mask(bad)
        revenue = table["revenue"].where(table["revenue"] > 0)
        equity = table["equity"].where(table["equity"] > 0)
        assets = table["total_assets"].where(table["total_assets"] > 0)
        out = pd.DataFrame({
            "roe": table["net_income"] / equity,
            "fcf_margin": (table["cfo"] - table["capex"]) / revenue,
            "gross_margin": table["gross_profit"] / revenue,
            "op_margin": table["operating_income"] / revenue,
            "net_margin": table["net_income"] / revenue,
            "ep": table["net_income"] / mcap,
            "bp": table["equity"] / mcap,
            "rev_growth": revenue / table["revenue_prev"].where(table["revenue_prev"] > 0) - 1,
            "accruals": (table["net_income"] - table["cfo"]) / assets,
            "market_cap": mcap,
            "log_market_cap": np.log(mcap),
            "bad_mcap": bad,
        }, index=table.index)
        frames.append(out.rename_axis("symbol").reset_index().assign(date=close.index[i]))
    return pd.concat(frames, ignore_index=True)[COLUMNS] if frames else pd.DataFrame(columns=COLUMNS)
