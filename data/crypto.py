"""Binance: spot, futures USDⓈ-M, funding. Lịch sử từ data.binance.vision, tháng hiện tại bù bằng REST công khai."""
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pandas as pd

from . import fetch
from .config import load_config
from .schema import PRICE
from .universe import crypto_universe

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION = "https://data.binance.vision/"
SPOT_REST = "https://api.binance.com/api/v3/klines"
FUT_REST = "https://fapi.binance.com/fapi/v1/"
THREADS = 32
CDN_RATE = 100  # file tĩnh trên data.binance.vision


def _list(prefix, tag):
    """Liệt kê S3 (Prefix hoặc Key), đủ mọi trang."""
    out, marker = [], ""
    while True:
        xml = fetch.get(S3, params={"delimiter": "/", "prefix": prefix, "marker": marker}).decode()
        found = re.findall(f"<{tag}>([^<]+)</{tag}>", xml)
        if tag == "Prefix":
            found = found[1:]  # phần tử đầu là chính prefix đang hỏi
        out += found
        if "<IsTruncated>true</IsTruncated>" not in xml:
            return out
        next_marker = re.search("<NextMarker>([^<]+)</NextMarker>", xml)
        marker = next_marker.group(1) if next_marker else out[-1]


def spot_symbols():
    cfg = load_config("data")["universe"]["crypto"]
    names = [p.rstrip("/").split("/")[-1] for p in _list("data/spot/monthly/klines/", "Prefix")]
    quote_ccy = cfg["quote"]
    bases = {n[:-len(quote_ccy)] for n in names if n.endswith(quote_ccy)}
    excluded = set(cfg["exclude_stablecoins"]) | set(cfg["exclude_tokenized_stocks"])

    def leveraged(base):
        return any(base.endswith(s) and base[:-len(s)] in bases for s in cfg["leveraged_suffixes"])

    return sorted(b + quote_ccy for b in bases if b not in excluded and not leveraged(b))


def _monthly(prefix, folder):
    """Tải mọi file zip tháng chưa có dưới prefix; trả danh sách đường dẫn."""
    keys = [k for k in _list(prefix, "Key") if k.endswith(".zip")]
    return [fetch.fetch(f"binance/{folder}/{k.rsplit('/', 1)[1]}", VISION + quote(k), per_second=CDN_RATE)
            for k in keys]


def _read_zip(path):
    with zipfile.ZipFile(path) as z:
        data = z.read(z.namelist()[0])
    header = 0 if data[:1].isalpha() else None
    return pd.read_csv(io.BytesIO(data), header=header)


def to_time(values):
    """ms; file spot từ 2025 dùng micro giây."""
    v = pd.to_numeric(values).astype("int64")
    v = v.where(v < 10**14, v // 1000)
    return pd.to_datetime(v, unit="ms").astype("datetime64[us]")


def parse_klines(rows, symbol):
    """rows: DataFrame theo thứ tự cột kline của Binance."""
    df = pd.DataFrame({"date": to_time(rows.iloc[:, 0]).dt.normalize(), "symbol": symbol})
    for i, c in enumerate(["open", "high", "low", "close"], start=1):
        df[c] = pd.to_numeric(rows.iloc[:, i]).astype(float)
    df["adj_close"] = df["close"]
    df["volume"] = pd.to_numeric(rows.iloc[:, 5]).astype(float)
    return df[list(PRICE)]


def _rest(folder, symbol, url, params, key):
    """Tháng hiện tại; 400 (mã đã ngừng / không có) coi là không có dữ liệu."""
    rel = f"binance/{folder}/rest/{symbol}.json"
    if not fetch.is_fresh(rel, True):
        month = pd.Timestamp.now("UTC").tz_localize(None).normalize().replace(day=1)
        query = {**params, "symbol": symbol, "startTime": int(month.timestamp() * 1000), "limit": 1000}
        try:
            content = fetch.get(url, params=query, tries=3)
        except RuntimeError as e:
            if "HTTP 400" not in str(e):
                raise
            content = b"[]"
        fetch.save(rel, content or b"[]", f"{url}?symbol={symbol}")
    return json.loads((fetch.raw_dir() / rel).read_bytes())


def redenominate(df, events):
    """events: {symbol, date, ratio}: quy giá trước `date` về đơn vị mới."""
    df = df.copy()
    for e in events:
        old = (df["symbol"] == e["symbol"]) & (df["date"] < pd.Timestamp(e["date"]))
        df.loc[old, ["open", "high", "low", "close", "adj_close"]] /= e["ratio"]
        df.loc[old, "volume"] *= e["ratio"]
    return df


def split_new_token(df, events):
    """events: {symbol, date, new_symbol}: cùng mã nhưng token khác kể từ `date`."""
    df = df.copy()
    for e in events:
        df.loc[(df["symbol"] == e["symbol"]) & (df["date"] >= pd.Timestamp(e["date"])), "symbol"] = e["new_symbol"]
    return df


def _fix_volume(df, symbol, url):
    """File zip cũ có khối lượng âm (tràn số); lấy lại đúng nến đó qua REST."""
    for i in df.index[df["volume"] < 0]:
        day = df.at[i, "date"]
        rel = f"binance/fix/{symbol}-{day:%Y%m%d}.json"
        ms = int(day.timestamp() * 1000)
        path = fetch.fetch(rel, f"{url}?symbol={symbol}&interval=1d&startTime={ms}&limit=1")
        df.at[i, "volume"] = float(json.loads(path.read_bytes())[0][5])
    return df


def _fill_gaps(df, folder, symbol, url):
    """Kho file thiếu một số ngày (vd. futures 03-04/2022); REST còn nến thì bù. Ngừng giao dịch thật thì REST cũng trống."""
    dates = df["date"].drop_duplicates().sort_values()
    step = dates.diff().dt.days
    frames = [df]
    for end, days in zip(dates[step > 1], step[step > 1]):
        start, stop = end - pd.Timedelta(days=int(days) - 1), end - pd.Timedelta(days=1)
        rel = f"binance/{folder}/gap/{symbol}-{start:%Y%m%d}-{stop:%Y%m%d}.json"
        if not fetch.is_fresh(rel, False):
            query = (f"{url}?symbol={symbol}&interval=1d&limit=1000&startTime={int(start.timestamp() * 1000)}"
                     f"&endTime={int(stop.timestamp() * 1000)}")
            try:
                content = fetch.get(query, tries=3)
            except RuntimeError as e:
                if "HTTP 400" not in str(e):
                    raise
                content = b"[]"
            fetch.save(rel, content or b"[]", query)
        rows = json.loads((fetch.raw_dir() / rel).read_bytes())
        if rows:
            found = parse_klines(pd.DataFrame(rows), symbol)
            frames.append(found[found["date"].between(start, stop) & (found["volume"] > 0)])
    return pd.concat(frames, ignore_index=True)


def klines(symbol, market):
    """market: spot | futures. Gồm cả nến tháng hiện tại, bỏ nến hôm nay (chưa đóng)."""
    src = "spot" if market == "spot" else "futures/um"
    files = _monthly(f"data/{src}/monthly/klines/{symbol}/1d/", f"{market}/{symbol}")
    if not files:
        return None
    frames = [parse_klines(_read_zip(f), symbol) for f in files]
    url = SPOT_REST if market == "spot" else FUT_REST + "klines"
    rows = _rest(market, symbol, url, {"interval": "1d"}, None)
    if rows:
        frames.append(parse_klines(pd.DataFrame(rows), symbol))
    df = _fix_volume(_fill_gaps(pd.concat(frames, ignore_index=True), market, symbol, url), symbol, url)
    today = pd.Timestamp(fetch.today())
    return df[df["date"] < today].drop_duplicates(["date", "symbol"], keep="first").sort_values("date")


def funding(symbol):
    files = _monthly(f"data/futures/um/monthly/fundingRate/{symbol}/", f"funding/{symbol}")
    frames = [_read_zip(f) for f in files]
    frames = [pd.DataFrame({"time": to_time(f.iloc[:, 0]), "funding_rate": f.iloc[:, -1].astype(float)})
              for f in frames]
    rows = _rest("funding", symbol, FUT_REST + "fundingRate", {}, None)
    if rows:
        r = pd.DataFrame(rows)
        frames.append(pd.DataFrame({"time": to_time(r["fundingTime"]), "funding_rate": r["fundingRate"].astype(float)}))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["time"] = df["time"].dt.floor("min")  # giờ thu funding lệch vài mili giây
    df["date"] = df["time"].dt.normalize()
    df["symbol"] = symbol
    df = df[df["time"] < pd.Timestamp(fetch.today())]
    return df.drop_duplicates(["time", "symbol"]).sort_values("time")[["time", "date", "symbol", "funding_rate"]]


def _pool(fn, items):
    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(fn, items))


def stock_contracts(info, stocks, coins):
    """Perpetual cổ phiếu Mỹ có mã trong bảng giá stocks: {hợp đồng: mã stocks}. Bỏ hợp đồng trùng tên một coin."""
    out = {}
    for x in info["symbols"]:
        if x.get("contractType") != "TRADIFI_PERPETUAL" or x.get("underlyingType") != "EQUITY" or x["quoteAsset"] != "USDT":
            continue
        stock = {"BRKB": "BRK-B"}.get(x["baseAsset"], x["baseAsset"])
        if stock in stocks and x["symbol"] not in coins:
            out[x["symbol"]] = stock
    return out


def perp_split_events(k, symbol, splits):
    """Split cổ phiếu mà giá hợp đồng cũng nhảy đúng tỷ lệ đó: cần quy giá trước ngày split."""
    events = []
    for day, ratio in zip(splits["date"], splits["ratio"]):
        before, after = k.loc[k["date"] < day, "close"], k.loc[k["date"] >= day, "close"]
        if len(before) and len(after) and abs(after.iloc[0] * ratio / before.iloc[-1] - 1) < 0.2 and abs(ratio - 1) > 0.3:
            events.append({"symbol": symbol, "date": day, "ratio": ratio})
    return events


def build_stock_perps(stock_prices, splits, coins):
    """(giá, funding, ánh xạ). Chỉ giữ hợp đồng có giá trung vị lệch cổ phiếu dưới 10% (chắc là cùng tài sản)."""
    path = fetch.fetch("binance/exchangeInfo_futures.json", FUT_REST + "exchangeInfo", refresh=True)
    contracts = stock_contracts(json.loads(path.read_bytes()), set(stock_prices["symbol"]), set(coins))
    results = _pool(lambda s: (s, klines(s, "futures"), funding(s)), sorted(contracts))
    prices, rates, mapping = [], [], []
    for symbol, k, f in results:
        if k is None or f is None:
            continue
        k = redenominate(k, perp_split_events(k, symbol, splits[splits["symbol"] == contracts[symbol]]))
        stock = stock_prices[stock_prices["symbol"] == contracts[symbol]].set_index("date")["close"]
        ratio = (k.set_index("date")["close"] / stock).dropna()
        if ratio.empty or abs(ratio.median() - 1) > 0.10:
            continue
        prices.append(k)
        rates.append(f)
        mapping.append((symbol, contracts[symbol], k["date"].min()))
    mapping = pd.DataFrame(mapping, columns=["symbol", "stock", "first_date"])
    print(f"stock perpetual: {len(mapping)}/{len(contracts)} hợp đồng có giá để so", flush=True)
    if not prices:
        return None, None, mapping
    return pd.concat(prices, ignore_index=True), pd.concat(rates, ignore_index=True), mapping


def build_spot():
    cfg = load_config("data")
    symbols = spot_symbols()
    print(f"spot: {len(symbols)} cặp USDT (cả đã ngừng)", flush=True)
    df = pd.concat([f for f in _pool(lambda s: klines(s, "spot"), symbols) if f is not None], ignore_index=True)
    df = df[df["date"] >= pd.Timestamp(cfg["start"]["crypto_spot"])]
    df = split_new_token(redenominate(df, cfg["crypto_redenominations"]), cfg["crypto_new_token"])
    ever = sorted(crypto_universe(df, cfg["universe"]["crypto"])["symbol"].unique())
    ever = sorted(set(ever) | {"BTCUSDT"})
    print(f"spot: {df['symbol'].nunique()} cặp có dữ liệu, {len(ever)} cặp từng vào top vũ trụ", flush=True)
    return df[df["symbol"].isin(ever)].sort_values(["date", "symbol"]).reset_index(drop=True), symbols


def build_futures(spot_universe):
    """Futures + funding cho các mã từng vào vũ trụ spot. Mã giá nhỏ nằm ở hợp đồng 1000X, quy về 1 coin."""
    cfg = load_config("data")
    listed = {p.rstrip("/").split("/")[-1] for p in _list("data/futures/um/monthly/klines/", "Prefix")}
    contracts = {}
    for s in spot_universe:
        for name, mult in ((s, 1), ("1000" + s, 1000), ("1000000" + s, 1000000)):
            if name in listed:
                contracts[s] = (name, mult)
                break
    start = pd.Timestamp(cfg["start"]["crypto_futures"])

    def one(symbol):
        name, mult = contracts[symbol]
        k, f = klines(name, "futures"), funding(name)
        if k is not None:
            k = k.assign(symbol=symbol, **{c: k[c] / mult for c in ["open", "high", "low", "close", "adj_close"]},
                         volume=k["volume"] * mult)
        return k, None if f is None else f.assign(symbol=symbol)

    results = _pool(one, sorted(contracts))
    out = []
    for i, cols in ((0, ["date", "symbol"]), (1, ["time", "symbol"])):
        df = pd.concat([r[i] for r in results if r[i] is not None], ignore_index=True)
        if i == 0:
            df = redenominate(df, cfg["crypto_redenominations"])
        out.append(df[df["date"] >= start].sort_values(cols).reset_index(drop=True))
    print(f"futures: {len(contracts)}/{len(spot_universe)} mã có hợp đồng", flush=True)
    return out[0], out[1], {s: n for s, (n, m) in contracts.items() if m != 1}
