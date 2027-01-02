"""Giá stocks (yfinance), split, factor Kenneth French."""
import io as _io
import zipfile

import pandas as pd
import yfinance as yf

from . import fetch, io
from .config import cache_dir, load_config
from .schema import PRICE

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
BATCH = 50


def _end():
    return pd.Timestamp(fetch.today())  # yfinance: end không gồm; bỏ nến hôm nay


def _truncated(path, new):
    """Yahoo cắt lịch sử mã vừa hủy niêm yết: chuỗi mới bắt đầu muộn hơn file đang có trên 30 ngày."""
    if not path.exists():
        return False
    old = pd.read_parquet(path, columns=["Close"]).dropna()
    return len(old) > 0 and _day(new.index[0]) > _day(old.index[0]) + pd.Timedelta(days=30)


def _day(t):
    return pd.Timestamp(t).tz_localize(None).normalize()


def yahoo_history(symbols):
    """Lịch sử từng mã vào raw/yfinance/<mã>.parquet. Mã đã tải trong ngày thì bỏ qua."""
    yf.set_tz_cache_location(str(cache_dir() / "yfinance"))
    bench = load_config("strategy")["stocks"]["benchmark"]
    start = load_config("data")["start"]["fundamentals"]  # sớm hơn mốc stocks để đủ cửa sổ 12 tháng
    todo = [s for s in symbols if not fetch.is_fresh(f"yfinance/{s}.parquet", True)
            and not fetch.is_fresh(f"yfinance/{s}.none", True)]  # .none: hôm nay đã hỏi, Yahoo không có
    print(f"yfinance: {len(todo)}/{len(symbols)} mã cần tải", flush=True)
    folder = fetch.raw_dir() / "yfinance"
    absent, loaded, cut = set(), 0, []
    for attempt in range(2):
        missing = []
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            data = yf.download(batch, start=start, end=str(_end().date()), auto_adjust=False, actions=True,
                               group_by="ticker", threads=8, progress=False)
            got = 0
            for s in batch:
                df = data[s].dropna(subset=["Close"]) if s in data.columns.get_level_values(0) else data.iloc[:0]
                if df.empty:
                    missing.append(s)
                    continue
                path = folder / f"{s}.parquet"
                got += 1
                if _truncated(path, df):
                    cut.append(s)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                df.rename_axis(columns=None).to_parquet(path)
                fetch.record(f"yfinance/{s}.parquet", f"yfinance:{s}", path.read_bytes())
            loaded += got
            if got:  # cả lô không tải được thì có thể là lỗi mạng: không kết luận "không có"
                absent |= set(batch) & set(missing)
        todo = missing
        if not todo:
            break
    if cut:
        print(f"yfinance: {len(cut)} mã bị Yahoo cắt lịch sử (thường là vừa hủy niêm yết), giữ file cũ: "
              f"{', '.join(cut[:20])}", flush=True)
    had = [s for s in todo if (folder / f"{s}.parquet").exists()]
    if todo and not loaded and (had or bench in todo):
        raise RuntimeError(f"Không kết nối được Yahoo: 0/{len(todo)} mã trả dữ liệu. Giữ nguyên file giá cũ; "
                           "kiểm mạng rồi chạy lại `run.py update`")
    if had:
        print(f"yfinance: {len(had)} mã từng có giá nhưng lần này không trả dữ liệu, giữ file cũ: "
              f"{', '.join(had[:20])}", flush=True)
    for s in sorted(absent & set(todo) - set(had)):
        fetch.save(f"yfinance/{s}.none", b"", f"yfinance:{s}")


def parse_yahoo(df, symbol):
    """(PRICE, splits) từ bảng yfinance auto_adjust=False. Dòng thiếu giá thì bỏ, không lấp."""
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
    dates = pd.DatetimeIndex(df.index).tz_localize(None).normalize().astype("datetime64[us]")
    prices = pd.DataFrame({"date": dates, "symbol": symbol})
    for col, src in zip(list(PRICE)[2:], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]):
        prices[col] = df[src].to_numpy(dtype=float)
    ratio = df.get("Stock Splits", pd.Series(0.0, index=df.index)).fillna(0).to_numpy()
    splits = pd.DataFrame({"date": dates[ratio > 0], "symbol": symbol, "ratio": ratio[ratio > 0]})
    return prices, splits


def overlaps(dates, intervals):
    """Có giá nào nằm trong khoảng thành viên không."""
    return any(((dates >= a) & ((dates < b) if pd.notna(b) else True)).any() for a, b in intervals)


def is_stub(dates, intervals):
    """Mẩu vụn: dưới 20 dòng dù mã đã vào chỉ số trên 60 ngày trước dòng đầu. Mã mới niêm yết không dính."""
    return len(dates) < 20 and dates.min() > min(a for a, _ in intervals) + pd.Timedelta(days=60)


def build_stocks(membership):
    """Ghi benchmark; trả (giá, split, {mã: lý do không có giá}).

    Chuỗi giá không chạm khoảng thành viên nào là của công ty khác dùng lại mã: bỏ cả chuỗi.
    """
    cfg = load_config("data")
    bench = load_config("strategy")["stocks"]["benchmark"]
    symbols = sorted(membership["symbol"].unique())
    spans = {s: list(zip(g["start_date"], g["end_date"])) for s, g in membership.groupby("symbol")}
    since = pd.Timestamp(cfg["start"]["stocks"])
    yahoo_history([*symbols, bench])
    prices, splits, missing = [], [], {}
    for s in [*symbols, bench]:
        path = fetch.raw_dir() / "yfinance" / f"{s}.parquet"
        none = path.with_suffix(".none")
        if not path.exists():
            missing[s] = "Yahoo không có dữ liệu" if none.exists() else "không tải được (lỗi mạng?), chạy lại"
            continue
        p, sp = parse_yahoo(pd.read_parquet(path), s)
        if s != bench and not overlaps(p["date"][p["date"] >= since], spans[s]):
            missing[s] = "mã bị công ty khác dùng lại (giá không trùng thời gian thành viên)"
            continue
        if s != bench and is_stub(p["date"], spans[s]):
            missing[s] = "Yahoo chỉ còn vài dòng giá sau khi hủy niêm yết"
            continue
        prices.append(p)
        splits.append(sp)
    prices = pd.concat(prices, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    splits = pd.concat(splits, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    is_bench = prices["symbol"] == bench
    if not is_bench.any():
        raise RuntimeError(f"Không tải được mốc {bench}")
    io.write_table(prices[is_bench].reset_index(drop=True), "stocks_benchmark")
    return prices[~is_bench].reset_index(drop=True), splits[splits["symbol"] != bench].reset_index(drop=True), missing


def parse_french(text):
    """CSV của thư viện French: chỉ lấy các dòng ngày YYYYMMDD, đơn vị % -> số thập phân."""
    lines = text.splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith(",") and len(l.split(",")) > 1)
    cols = [c.strip().lower().replace("-", "_") for c in lines[head].split(",")][1:]
    rows = [l.split(",") for l in lines[head + 1:] if l[:8].isdigit()]
    df = pd.DataFrame([r[1:] for r in rows], columns=cols).astype(float)
    df = df.where(df > -99)  # -99.99 / -999 = thiếu
    df.insert(0, "date", pd.to_datetime([r[0] for r in rows], format="%Y%m%d").astype("datetime64[us]"))
    df[cols] = df[cols] / 100
    return df


def build_factors():
    frames = []
    for name in ["F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"]:
        path = fetch.fetch(f"french/{name}", FRENCH + name, refresh=True)
        with zipfile.ZipFile(_io.BytesIO(path.read_bytes())) as z:
            frames.append(parse_french(z.read(z.namelist()[0]).decode("latin-1")))
    df = frames[0].merge(frames[1], on="date", how="inner")
    df = df[df["date"] >= pd.Timestamp(load_config("data")["start"]["factors"])].dropna()
    return df[["date", "mkt_rf", "smb", "hml", "rmw", "cma", "mom", "rf"]].reset_index(drop=True)
