"""Vũ trụ theo ngày."""
import pandas as pd

from .fundamental import split_factor
from .price import row_at, wide


def stock_universe(prices, membership, splits, dates, cfg):
    """date, symbol, sector: thành viên tại ngày t, giá CHƯA điều chỉnh >= mức tối thiểu, ADV đủ lớn."""
    close, value = wide(prices, "close"), wide(prices, "close") * wide(prices, "volume")
    window = cfg["adv_window_days"]
    adv = value.rolling(window, min_periods=window // 2).mean()
    frames = []
    for date in pd.DatetimeIndex(dates):
        i = row_at(close.index, date)
        if i < 0:
            continue
        day = close.index[i]
        m = membership[(membership["start_date"] <= day)
                       & (membership["end_date"].isna() | (day < membership["end_date"]))]
        m = m.drop_duplicates("symbol")[["symbol", "sector"]]
        m = m[m["symbol"].isin(close.columns)]
        raw = close.iloc[i].reindex(m["symbol"]).to_numpy() * split_factor(splits, m["symbol"], [day] * len(m))
        keep = (raw >= cfg["min_price_usd"]) & (adv.iloc[i].reindex(m["symbol"]).to_numpy() >= cfg["min_adv_usd"])
        frames.append(m[keep].assign(date=day))
    columns = ["date", "symbol", "sector"]
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)


def one_class(features, issuers):
    """Nhiều hạng cổ phiếu của một công ty (cùng mã CIK) thì mỗi ngày chỉ giữ hạng có `adv` cao nhất."""
    if not issuers:
        return features
    issuer = features["symbol"].map(issuers).astype(object)
    issuer = issuer.where(issuer.notna(), features["symbol"].astype(object))
    order = features.assign(issuer=issuer).sort_values(["date", "adv"], ascending=[True, False], kind="stable")
    keep = order.drop_duplicates(["date", "issuer"]).index
    return features.loc[features.index.isin(keep)].reset_index(drop=True)


def excluded_crypto(symbols, cfg):
    """Stablecoin, token đòn bẩy (đuôi UP/DOWN... của một coin có thật), cổ phiếu token hóa (theo danh sách)."""
    quote = cfg["quote"]
    bases = {s[:-len(quote)] for s in symbols if s.endswith(quote)}
    stable = set(cfg["exclude_stablecoins"])
    tokenized = set(cfg.get("exclude_tokenized_stocks", []))
    out = set()
    for symbol in symbols:
        base = symbol[:-len(quote)] if symbol.endswith(quote) else None
        leveraged = base and any(base.endswith(x) and base[:-len(x)] in bases for x in cfg["leveraged_suffixes"])
        if base is None or base in stable or leveraged or base in tokenized or symbol in tokenized:
            out.add(symbol)
    return out


def crypto_universe(prices, dates, cfg):
    """date, symbol: top_n theo giá trị giao dịch cửa sổ, đã niêm yết trên min_listing_days, còn giao dịch."""
    prices = prices[~prices["symbol"].isin(excluded_crypto(prices["symbol"].unique(), cfg))]
    close = wide(prices, "close")
    value = close * wide(prices, "volume")
    window = cfg["volume_window_days"]
    volume = value.rolling(f"{window}D", min_periods=1).sum() / window
    first = prices.groupby("symbol")["date"].min()
    frames = []
    for date in pd.DatetimeIndex(dates):
        i = row_at(close.index, date)
        if i < 0:
            continue
        day = close.index[i]
        alive = close.iloc[i].notna() & ((day - first.reindex(close.columns)).dt.days > cfg["min_listing_days"])
        top = volume.iloc[i][alive.to_numpy()].sort_values(ascending=False, kind="stable").head(cfg["top_n"])
        frames.append(pd.DataFrame({"date": day, "symbol": top.index}))
    columns = ["date", "symbol"]
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)
