from pandas.api import types as pt

PRICE = {"date": "date", "symbol": "str", "open": "num", "high": "num", "low": "num",
         "close": "num", "adj_close": "num", "volume": "num"}

# tên bảng: (đường dẫn trong processed/, cột, khóa, cột ngày dùng để cắt holdout)
TABLES = {
    "stocks_prices": ("stocks/prices.parquet", PRICE, ["date", "symbol"], "date"),
    "stocks_benchmark": ("stocks/benchmark.parquet", PRICE, ["date", "symbol"], "date"),
    "fundamentals": ("stocks/fundamentals.parquet",
                     {"symbol": "str", "period_end": "date", "filed": "date", "field": "str", "value": "num"},
                     ["symbol", "period_end", "field"], "filed"),
    # mã -> công ty phát hành; issuer = CIK nhỏ nhất của nhóm mã chung CIK (GOOG, GOOGL cùng issuer)
    "issuers": ("stocks/issuers.parquet", {"symbol": "str", "cik": "num", "issuer": "num"}, ["symbol", "cik"], None),
    "membership": ("stocks/membership.parquet",
                   {"symbol": "str", "start_date": "date", "end_date": "date", "sector": "str"},
                   ["symbol", "start_date"], None),
    "splits": ("stocks/splits.parquet", {"date": "date", "symbol": "str", "ratio": "num"},
               ["date", "symbol"], None),
    "crypto_spot": ("crypto/spot.parquet", PRICE, ["date", "symbol"], "date"),
    "crypto_futures": ("crypto/futures.parquet", PRICE, ["date", "symbol"], "date"),
    "funding": ("crypto/funding.parquet",
                {"time": "date", "date": "date", "symbol": "str", "funding_rate": "num"},
                ["time", "symbol"], "date"),
    # perpetual cổ phiếu Binance: bảng riêng để không lọt vào vũ trụ crypto
    "stock_perps": ("crypto/stock_perps.parquet", PRICE, ["date", "symbol"], "date"),
    "stock_perps_funding": ("crypto/stock_perps_funding.parquet",
                            {"time": "date", "date": "date", "symbol": "str", "funding_rate": "num"},
                            ["time", "symbol"], "date"),
    "factors": ("reference/factors.parquet",
                {"date": "date", **{c: "num" for c in ["mkt_rf", "smb", "hml", "rmw", "cma", "mom", "rf"]}},
                ["date"], "date"),
}

FUNDAMENTAL_FLOW = ["revenue", "gross_profit", "operating_income", "net_income", "cfo", "capex"]
FUNDAMENTAL_STOCK = ["equity", "total_assets", "shares_outstanding"]
FUNDAMENTAL_FIELDS = FUNDAMENTAL_FLOW + FUNDAMENTAL_STOCK

_CHECK = {"date": pt.is_datetime64_dtype, "num": pt.is_numeric_dtype, "str": pt.is_string_dtype}


def validate(df, table):
    _, cols, key, _ = TABLES[table]
    if list(df.columns) != list(cols):
        raise ValueError(f"{table}: cột {list(df.columns)}, cần {list(cols)}")
    for c, kind in cols.items():
        if not _CHECK[kind](df[c]):
            raise ValueError(f"{table}.{c}: kiểu {df[c].dtype}, cần {kind}")
    if df.duplicated(key).any():
        raise ValueError(f"{table}: trùng khóa {key}")
    if table == "fundamentals" and not df["field"].isin(FUNDAMENTAL_FIELDS).all():
        raise ValueError(f"fundamentals: field lạ {sorted(set(df['field']) - set(FUNDAMENTAL_FIELDS))}")
    return df
