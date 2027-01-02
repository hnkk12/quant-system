"""Đọc/ghi bảng processed. Mặc định CẮT holdout; chỉ mở khi chạy kiểm cuối."""
import os

import pandas as pd

from .config import data_dir, load_config
from .schema import TABLES, validate


def table_path(table):
    return data_dir() / "processed" / TABLES[table][0]


def holdout_start():
    return pd.Timestamp(load_config("data")["holdout"]["start"])


def write_table(df, table):
    validate(df, table)
    path = table_path(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")  # ghi nguyên tử: phiên khác đang đọc không thấy file dở
    df.to_parquet(temp, index=False)
    os.replace(temp, path)
    return path


def read_table(table, start=None, end=None, symbols=None, include_holdout=False):
    path = table_path(table)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}; kiểm QF_DATA_DIR hoặc chạy `run.py update`")
    df = validate(pd.read_parquet(path), table)
    date_col = TABLES[table][3]
    if date_col:
        keep = pd.Series(True, index=df.index)
        if not include_holdout:
            keep &= df[date_col] < holdout_start()
        if start is not None:
            keep &= df[date_col] >= pd.Timestamp(start)
        if end is not None:
            keep &= df[date_col] <= pd.Timestamp(end)
        df = df[keep]
    if symbols is not None:
        df = df[df["symbol"].isin(symbols)]
    return df.reset_index(drop=True)


def load_prices(market, **kw):
    """market: stocks | crypto_spot | crypto_futures"""
    return read_table("stocks_prices" if market == "stocks" else market, **kw)


def load_benchmark(market, **kw):
    cfg = load_config("strategy")
    if market == "stocks":
        return read_table("stocks_benchmark", symbols=[cfg["stocks"]["benchmark"]], **kw)
    return read_table("crypto_spot", symbols=[cfg["crypto"]["benchmark"]], **kw)


def load_fundamentals(asof=None, **kw):
    """asof: chỉ giữ bản ghi filed < asof (nộp trong ngày asof chưa được dùng)."""
    df = read_table("fundamentals", **kw)
    if asof is not None:
        df = df[df["filed"] < pd.Timestamp(asof)].reset_index(drop=True)
    return df


def load_issuers():
    """symbol, cik, issuer. Mã cùng `issuer` là các hạng cổ phiếu của một công ty."""
    return read_table("issuers")


def load_membership():
    return read_table("membership")


def members_on(date):
    m, d = load_membership(), pd.Timestamp(date)
    m = m[(m["start_date"] <= d) & (m["end_date"].isna() | (d < m["end_date"]))]
    return m[["symbol", "sector"]].reset_index(drop=True)


def load_splits(symbols=None):
    return read_table("splits", symbols=symbols)


def load_funding(**kw):
    return read_table("funding", **kw)


def load_factors(**kw):
    return read_table("factors", **kw)
