"""ETF đa tài sản (Yahoo) và chuỗi lãi suất, biến động (FRED) cho chương trình kiểu quỹ.

`python -m data.multi` ghi processed/multi/{prices,macro}.parquet.
"""
import io as _io

import numpy as np
import pandas as pd
import yfinance as yf

from . import fetch
from .config import cache_dir, data_dir

# tài sản -> quỹ/chỉ số thay thế dùng trước khi ETF ra đời (None = không kéo dài)
ASSETS = {"SPY": "VFINX", "IWM": "NAESX", "EFA": "VGTSX", "EEM": "VEIEX", "VNQ": "VGSIX", "SHY": "VFISX",
          "IEF": "VFITX", "TLT": "VUSTX", "TIP": "VIPSX", "LQD": "VFICX", "HYG": "VWEHX", "GLD": "GC=F",
          "DBC": "PCRIX", "UUP": "DX-Y.NYB"}
# chuỗi -> số ngày làm việc từ ngày quan sát tới ngày công bố (chỉ chuỗi giá thị trường, không bị sửa lại)
FRED = {"DGS3MO": 1, "DGS2": 1, "DGS5": 1, "DGS10": 1, "DGS30": 1, "DFF": 1, "DFII10": 1, "T10YIE": 1,
        "T10Y2Y": 1, "T10Y3M": 1, "BAA10Y": 1, "AAA10Y": 1, "VIXCLS": 0, "DTWEXBGS": 6}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
START = "1980-01-01"
COLUMNS = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume", "source"]


def out_dir():
    return data_dir() / "processed" / "multi"


def history(ticker):
    rel = f"yfinance_multi/{ticker}.parquet"
    path = fetch.raw_dir() / rel
    if not path.exists():
        yf.set_tz_cache_location(str(cache_dir() / "yfinance"))
        df = yf.Ticker(ticker).history(start=START, end=fetch.today(), auto_adjust=False, actions=True)
        if df.empty:
            raise RuntimeError(f"Yahoo không trả dữ liệu {ticker}")
        df.index = df.index.tz_localize(None).normalize()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        fetch.record(rel, f"yfinance:{ticker}", path.read_bytes())
    df = pd.read_parquet(path).dropna(subset=["Close", "Adj Close"])
    df = df[df["Close"] > 0]
    out = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    out.columns = COLUMNS[2:8]
    return out.rename_axis("date").reset_index().astype({"date": "datetime64[us]"})


def splice(etf, proxy, asset, proxy_name):
    """Trước phiên đầu của ETF: lợi suất tổng của `proxy`, nối thành một chuỗi adj_close liền mạch."""
    etf = etf.assign(symbol=asset, source=asset)
    if proxy is None:
        return etf[COLUMNS]
    common = proxy.merge(etf[["date", "adj_close"]], on="date", suffixes=("", "_etf"))
    if common.empty:
        raise RuntimeError(f"{asset}: không có ngày chung với {proxy_name}")
    join = common.iloc[0]
    before = proxy[proxy["date"] < join["date"]]
    level = before["adj_close"] * join["adj_close_etf"] / join["adj_close"]
    # quỹ tương hỗ chỉ có NAV cuối ngày: open/high/low/close = chuỗi đã nối
    before = before.assign(open=level, high=level, low=level, close=level, adj_close=level, volume=0.0,
                           symbol=asset, source=proxy_name)
    return pd.concat([before[COLUMNS], etf[etf["date"] >= join["date"]][COLUMNS]], ignore_index=True)


def build_prices():
    parts = [splice(history(a), history(p) if p else None, a, p) for a, p in ASSETS.items()]
    return pd.concat(parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)


def parse_fred(text, series, lag):
    """date (ngày quan sát), series, value, available (ngày công bố sớm nhất; tại ngày t chỉ dùng available < t)."""
    df = pd.read_csv(_io.BytesIO(text), na_values=["."])
    df.columns = ["date", "value"]
    df = df.dropna()
    date = pd.to_datetime(df["date"])
    available = np.busday_offset(date.to_numpy().astype("datetime64[D]"), lag, roll="forward")
    return pd.DataFrame({"date": date.astype("datetime64[us]"), "series": series, "value": df["value"].astype(float),
                         "available": pd.Series(available, index=df.index).astype("datetime64[us]")})


def build_macro():
    parts = []
    for series, lag in FRED.items():
        path = fetch.fetch(f"fred/{series}.csv", FRED_URL.format(series), per_second=2)
        parts.append(parse_fred(path.read_bytes(), series, lag))
    return pd.concat(parts, ignore_index=True).sort_values(["date", "series"]).reset_index(drop=True)


def run():
    out_dir().mkdir(parents=True, exist_ok=True)
    prices, macro = build_prices(), build_macro()
    prices.to_parquet(out_dir() / "prices.parquet", index=False)
    macro.to_parquet(out_dir() / "macro.parquet", index=False)
    return prices, macro


if __name__ == "__main__":
    p, m = run()
    g = p.groupby(["symbol", "source"])["date"].agg(["min", "max", "size"])
    print(g.to_string())
    print(m.groupby("series")["date"].agg(["min", "max", "size"]).to_string())
    r = p.sort_values(["symbol", "date"]).groupby("symbol")["adj_close"].pct_change()
    big = p.sort_values(["symbol", "date"]).assign(r=r)
    print(big[big.r.abs() > 0.12][["date", "symbol", "source", "r"]].to_string())
