"""Bản kéo dài của dữ liệu cổ phiếu (processed/stocks_v2). Không ghi vào raw/ hay processed/ của bản cũ.

`python -m data.stocks_v2 universe|prices|fundamentals|announcements`
"""
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

from . import class_shares, download, fetch, fundamentals, quality, universe
from .config import cache_dir, data_dir, load_config
from .insider import v2_dir
from features.fundamental import split_factor

SINCE = pd.Timestamp("2006-01-01")  # bảng giao dịch nội bộ bắt đầu từ 2006
PRICE_START = "2005-01-01"
# Công ty cũ khác hẳn công ty đang giữ mã (giả định, rà tay): tách ra mã riêng để không mượn giá của công ty sau.
OLD_COMPANIES = [
    {"ticker": "WM", "before": "2008-10-01", "symbol": "WM-OLD"},   # Washington Mutual, không phải Waste Management
    {"ticker": "CB", "before": "2016-01-15", "symbol": "CB-OLD"},   # Chubb Corp; CB nay là ACE
    {"ticker": "TT", "before": "2008-07-01", "symbol": "TT-OLD"},   # Trane cũ (American Standard); TT nay là Ingersoll-Rand
    {"ticker": "ASD", "before": "2008-07-01", "symbol": "TT-OLD"},
    {"ticker": "Q", "before": "2012-01-01", "symbol": "Q-OLD"},     # Qwest, không phải IQVIA
    {"ticker": "BMS", "before": "2019-06-01", "symbol": "BMS-OLD"},  # Bemis; Yahoo AMCR trước 2019 là Amcor
    {"ticker": "MWV", "before": "2024-07-01", "symbol": "WRK-OLD"},  # MeadWestvaco, WestRock; Yahoo SW là Smurfit
    {"ticker": "WRK", "before": "2024-07-01", "symbol": "WRK-OLD"},
]
# Chuỗi Yahoo lệch xa giá giao dịch trên Form 4 của đúng CIK ở nhiều năm: là công ty khác dùng lại mã
WRONG_SERIES = ["CPWR", "GENZ", "GR", "SII"]  # SII: Yahoo là Sprott, không phải Smith International
SAME_COMPANY = ["ASH", "DINO"]  # đổi CIK do lập công ty mẹ mới, không phải công ty khác


def _old(name):
    return pd.read_parquet(data_dir() / "processed" / "stocks" / f"{name}.parquet")


def detail_intervals():
    raw = fetch.raw_dir() / "sp500"
    kw = dict(keep_default_na=False, na_values=[""])
    intervals = pd.read_csv(raw / "intervals.csv", parse_dates=["start_date", "end_date"], **kw)
    changes = pd.read_csv(raw / "changes.csv", parse_dates=["date"], **kw)
    detail = universe.apply_overrides(universe.build_intervals(intervals, universe.rename_map(changes), SINCE),
                                      load_config("data")["ticker_overrides"] + OLD_COMPANIES)
    return detail[detail["end_date"].isna() | (detail["end_date"] > SINCE)]


def old_wiki():
    """[(ngày, bảng)] các bản Wikipedia 2008-2015 (mỗi năm một bản); bản không đọc được thì bỏ, có in ra."""
    out = []
    for year in range(2008, 2016):
        day = f"{year}-07-01"
        meta = fetch.fetch(f"wikipedia/{day}.rev.json",
                           f"{universe.WIKI}api.php?action=query&prop=revisions&titles={universe.PAGE}&rvlimit=1"
                           f"&rvstart={day}T00:00:00Z&rvprop=ids|timestamp&format=json", per_second=1)
        rev = next(iter(json.loads(meta.read_bytes())["query"]["pages"].values()))["revisions"][0]["revid"]
        path = fetch.fetch(f"wikipedia/{rev}.txt", f"{universe.WIKI}index.php?title={universe.PAGE}&oldid={rev}&action=raw",
                           per_second=1)
        table = universe.parse_wiki(path.read_text(encoding="utf-8"))
        print(f"wiki {day}: {len(table)} mã, {table['cik'].notna().sum()} có CIK, {table['sector'].notna().sum()} có ngành")
        if len(table) >= 400:
            out.append((pd.Timestamp(day), table))
    return out


def filing_cik(tickers, start, end, names):
    """CIK khai Form 3/4/5 nhiều nhất dưới các mã `names` trong [start, end) (None nếu không có)."""
    end = pd.Timestamp(fetch.today()) if pd.isna(end) else end
    quarters = [str(p).lower() for p in pd.period_range(max(start, SINCE), end, freq="Q")]
    hit = tickers[tickers["symbol"].isin(names) & tickers["quarter"].isin(quarters)]
    if hit.empty:
        return None, 0
    total = hit.groupby("cik")["n"].sum()
    return int(total.idxmax()), int(total.max())


def build_universe():
    detail = detail_intervals()
    tickers = pd.read_parquet(v2_dir() / "ticker_cik.parquet")
    old_issuers = _old("issuers")
    old_member = _old("membership")
    sectors = dict(zip(old_member["symbol"], old_member["sector"]))
    ciks = {s: set(g["cik"].astype(int)) for s, g in old_issuers.groupby("symbol")}
    for day, table in old_wiki():
        active = detail[(detail["start_date"] <= day) & (detail["end_date"].isna() | (day < detail["end_date"]))]
        by_ticker = dict(zip(active["ticker"], active["symbol"]))
        for t, sector, cik in table.itertuples(index=False):
            symbol = by_ticker.get(t)
            if symbol and isinstance(sector, str):
                sectors.setdefault(symbol, "Communication Services" if sector.startswith("Telecom") else sector)
            if symbol and pd.notna(cik) and cik < 3e6:
                ciks.setdefault(symbol, set()).add(int(cik))
    # CIK theo hồ sơ nội bộ cho từng khoảng: mã đã hủy niêm yết hoặc công ty đổi CIK
    for r in detail.itertuples():
        cik, n = filing_cik(tickers, r.start_date, r.end_date, {r.ticker, r.ticker.replace("-", "")})
        if cik and n >= 5 and (r.symbol not in ciks or r.start_date < pd.Timestamp("2016-01-01")):
            ciks.setdefault(r.symbol, set()).add(cik)
    membership = universe.merge_intervals(detail)
    sectors = {**load_config("data")["sector_overrides"], **sectors}
    membership["sector"] = membership["symbol"].map(sectors).fillna("Unknown")
    for c in ["start_date", "end_date"]:
        membership[c] = membership[c].astype("datetime64[us]")
    symbols = sorted(membership["symbol"].unique())
    group = {}
    for cs in (ciks.get(s) for s in symbols):
        if cs:
            old = {group.get(c, c) for c in cs}
            new = min(old)
            group.update({c: new for c, g in group.items() if g in old})
            group.update({c: new for c in cs})
    issuers = pd.DataFrame([(s, c, group[c]) for s in symbols for c in sorted(ciks.get(s, ()))],
                           columns=["symbol", "cik", "issuer"])
    membership.to_parquet(v2_dir() / "membership.parquet", index=False)
    issuers.to_parquet(v2_dir() / "issuers.parquet", index=False)
    none = sorted(set(symbols) - set(issuers["symbol"]))
    print(f"{len(symbols)} mã, {issuers['cik'].nunique()} CIK, {len(none)} mã không có CIK: {none}")
    print("ngành Unknown:", int((membership["sector"] == "Unknown").sum()))


def _yahoo(symbols):
    """Lịch sử từ 2005 vào raw/yfinance_v2; mã Yahoo không còn thì dùng file cũ raw/yfinance (từ 2014)."""
    yf.set_tz_cache_location(str(cache_dir() / "yfinance"))
    folder = fetch.raw_dir() / "yfinance_v2"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [s for s in symbols if not (folder / f"{s}.parquet").exists() and not (folder / f"{s}.none").exists()]
    print(f"yfinance: {len(todo)} mã cần tải", flush=True)
    for attempt in range(2):
        missing = []
        for i in range(0, len(todo), 50):
            batch = todo[i:i + 50]
            data = yf.download(batch, start=PRICE_START, end=fetch.today(), auto_adjust=False, actions=True,
                               group_by="ticker", threads=8, progress=False)
            for s in batch:
                df = data[s].dropna(subset=["Close"]) if s in data.columns.get_level_values(0) else data.iloc[:0]
                if df.empty:
                    missing.append(s)
                    continue
                path = folder / f"{s}.parquet"
                df.rename_axis(columns=None).to_parquet(path)
                fetch.record(f"yfinance_v2/{s}.parquet", f"yfinance:{s}", path.read_bytes())
            print(f"  {i + len(batch)}/{len(todo)}", flush=True)
        todo = missing
    for s in todo:
        (folder / f"{s}.none").write_bytes(b"")


def price_check():
    """Theo (mã, năm): trung vị |log(giá giao dịch trên Form 4 / close chưa chỉnh)| của đúng CIK."""
    trades = pd.read_parquet(v2_dir() / "insider_trades.parquet", columns=["cik", "trans_date", "price"])
    issuers = pd.read_parquet(v2_dir() / "issuers.parquet")
    prices = pd.read_parquet(v2_dir() / "prices.parquet", columns=["date", "symbol", "close"])
    x = issuers[["symbol", "cik"]].merge(trades[trades["price"] > 1], on="cik").merge(
        prices, left_on=["symbol", "trans_date"], right_on=["symbol", "date"])
    x["raw"] = x["close"] * split_factor(pd.read_parquet(v2_dir() / "splits.parquet"), x["symbol"], x["date"])
    x["error"] = np.log(x["price"] / x["raw"]).abs()
    out = x.groupby(["symbol", x["date"].dt.year])["error"].agg(["median", "size"]).reset_index()
    out.to_csv(v2_dir() / "price_check.csv", index=False)
    return out


def build_prices():
    membership = pd.read_parquet(v2_dir() / "membership.parquet")
    issuers = pd.read_parquet(v2_dir() / "issuers.parquet")
    tickers = pd.read_parquet(v2_dir() / "ticker_cik.parquet")
    bench = load_config("strategy")["stocks"]["benchmark"]
    symbols = sorted(membership["symbol"].unique())
    _yahoo([s for s in [*symbols, bench] if not s.endswith("-OLD")])
    prices, splits, status = [], [], {}
    for s in [*symbols, bench]:
        path, old = fetch.raw_dir() / "yfinance_v2" / f"{s}.parquet", fetch.raw_dir() / "yfinance" / f"{s}.parquet"
        have = [f for f in (path, old) if f.exists()]
        # mã vừa bị mua lại: Yahoo đôi khi chỉ còn trả một dòng, khi đó file cũ dài hơn
        source = max(have, key=lambda f: len(pd.read_parquet(f, columns=["Close"]))) if have else None
        if s in WRONG_SERIES:
            status[s] = "giá Yahoo lệch giá trên Form 4 (công ty khác dùng lại mã)"
            continue
        if source is None:
            status[s] = "không có dữ liệu"
            continue
        p, sp = download.parse_yahoo(pd.read_parquet(source), s)
        if s != bench:
            g = membership[membership["symbol"] == s]
            spans = list(zip(g["start_date"], g["end_date"]))
            if not download.overlaps(p["date"][p["date"] >= SINCE], spans):
                status[s] = "mã bị dùng lại (giá không trùng thời gian thành viên)"
                continue
            # mã đã rời chỉ số mà nay do công ty khác (CIK khác) giữ: chuỗi Yahoo là của công ty sau
            if g["end_date"].notna().all() and s not in SAME_COMPANY:
                now = tickers[(tickers["symbol"] == s) & (tickers["quarter"] >= "2025q1")]
                mine = set(issuers.loc[issuers["symbol"] == s, "cik"])
                if len(now) and mine and not mine & set(now["cik"]):
                    status[s] = "mã nay thuộc công ty khác (CIK khác)"
                    continue
        prices.append(p)
        splits.append(sp)
    prices = pd.concat(prices, ignore_index=True)
    splits = pd.concat(splits, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    prices = quality.apply_reviewed(prices, "stocks_prices", quality.load_reviewed())
    bad = (prices[["open", "high", "low", "close", "adj_close"]] <= 0).any(axis=1)
    print("bỏ dòng giá <= 0:", int(bad.sum()))
    prices = prices[~bad]
    is_bench = prices["symbol"] == bench
    prices[is_bench].reset_index(drop=True).to_parquet(v2_dir() / "benchmark.parquet", index=False)
    prices[~is_bench].reset_index(drop=True).to_parquet(v2_dir() / "prices.parquet", index=False)
    splits[splits["symbol"] != bench].to_parquet(v2_dir() / "splits.parquet", index=False)
    pd.Series(status, name="reason").rename_axis("symbol").reset_index().to_csv(v2_dir() / "no_price.csv", index=False)
    print(prices["symbol"].nunique() - 1, "mã có giá;", pd.Series(status).value_counts().to_dict())


def _facts_of(job):
    """Chạy trong tiến trình con: (chỉ tiêu, EPS pha loãng) của một mã."""
    symbol, ciks, splits, by_class = job
    paths = [fetch.raw_dir() / fundamentals._path(c)[0] for c in ciks]
    docs = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
    table = fundamentals.extract(docs, symbol, splits, by_class)
    frames = []
    for prio, tag in enumerate(["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]):
        df = fundamentals._facts(docs, "us-gaap", tag, "USD/shares")
        if df is not None and "start" in df:
            frames.append(df.dropna(subset=["start"])[["start", "end", "filed", "val"]].assign(prio=prio))
    eps = None
    if frames:
        q = fundamentals.quarterly(fundamentals._first(pd.concat(frames), ["start", "end"]))
        eps = pd.DataFrame({"symbol": symbol, "period_end": q["end"], "filed": q["filed"], "eps": q["val"]})
    return table, eps


def _class_shares(symbols, want):
    """Số cổ phiếu theo hạng (từ 2009). File submissions đã có thì dùng lại, không ghi đè."""
    keep = class_shares._cached
    class_shares._cached = lambda rel, url, make, refresh=False: keep(rel, url, make, False)
    one = class_shares._instance

    def skip_broken(cik, accession, agent):
        try:
            return one(cik, accession, agent)
        except RuntimeError as e:  # SEC trả lỗi kéo dài cho một hồ sơ: bỏ hồ sơ đó, không lưu
            print(f"bỏ hồ sơ {cik}/{accession}: {e}", flush=True)
            return []

    class_shares._instance = skip_broken
    rules = load_config("data")["shares_by_class"]
    return {s: class_shares.shares(sorted({*want[s], *rules[s].get("ciks", [])}), rules[s], fundamentals.user_agent(),
                                   "2009-01-01") for s in symbols if s in rules and s in want}


def build_fundamentals():
    issuers = pd.read_parquet(v2_dir() / "issuers.parquet")
    splits = pd.read_parquet(v2_dir() / "splits.parquet")
    symbols = sorted(pd.read_parquet(v2_dir() / "prices.parquet", columns=["symbol"])["symbol"].unique())
    want = {s: sorted(g["cik"].astype(int)) for s, g in issuers.groupby("symbol")}
    symbols = [s for s in symbols if s in want]
    every = sorted({c for s in symbols for c in want[s]})
    print(f"SEC companyfacts: {len(every)} CIK", flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda c: fundamentals._get(*fundamentals._path(c), refresh=False) and None, every))
    print("số cổ phiếu theo hạng", flush=True)
    by_class = _class_shares(symbols, want)
    jobs = [(s, want[s], splits[splits["symbol"] == s], by_class.get(s)) for s in symbols]
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(_facts_of, jobs, chunksize=4))
    table = pd.concat([t for t, _ in results if len(t)], ignore_index=True)
    table = table[table["period_end"] >= "2007-01-01"]
    table = table.astype({"period_end": "datetime64[us]", "filed": "datetime64[us]"})
    table = quality.apply_reviewed(table, "fundamentals", quality.load_reviewed())
    table = table.sort_values(["symbol", "period_end", "field"]).reset_index(drop=True)
    table.to_parquet(v2_dir() / "fundamentals.parquet", index=False)
    eps = pd.concat([e for _, e in results if e is not None], ignore_index=True)
    eps.sort_values(["symbol", "period_end"]).to_parquet(v2_dir() / "eps.parquet", index=False)
    print(len(table), table["symbol"].nunique(), "mã có chỉ tiêu;", eps["symbol"].nunique(), "mã có EPS")


def _submissions(cik):
    """{sic, rows: [[filed, accepted, items]]} của các 8-K mục 2.02. Lưu bản rút gọn, không tải lại."""
    rel = f"sec_submissions_v2/{cik:010d}.json.gz"
    path = fetch.raw_dir() / rel
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    url = class_shares.SUBMISSIONS + f"CIK{cik:010d}.json"
    content = class_shares._download(url, fundamentals.user_agent())
    out = {"sic": None, "rows": []}
    if content:
        main = json.loads(content)
        out["sic"] = main.get("sic")
        blocks = [main["filings"]["recent"]]
        for f in main["filings"].get("files", []):
            if f["filingTo"] >= PRICE_START:
                page = class_shares._download(class_shares.SUBMISSIONS + f["name"], fundamentals.user_agent())
                blocks.append(json.loads(page))
        for b in blocks:
            for form, filed, accepted, items, accession in zip(b["form"], b["filingDate"], b["acceptanceDateTime"],
                                                                b["items"], b["accessionNumber"]):
                if form == "8-K" and "2.02" in items.split(",") and filed >= PRICE_START:
                    out["rows"].append([filed, accepted, items, accession])
    fetch.save(rel, gzip.compress(json.dumps(out).encode(), 5), url)
    return out


def sic_sector(sic):
    """Ngành GICS gần đúng từ mã SIC (giả định), chỉ dùng cho mã Wikipedia không ghi ngành."""
    n = int(sic)
    table = [(1000, 1500, "Materials"), (1300, 1400, "Energy"), (1500, 1800, "Industrials"),
             (2000, 2200, "Consumer Staples"), (2200, 2600, "Consumer Discretionary"), (2600, 2700, "Materials"),
             (2700, 2800, "Communication Services"), (2800, 2900, "Materials"), (2830, 2840, "Health Care"),
             (2840, 2850, "Consumer Staples"), (2900, 3000, "Energy"), (3000, 3400, "Materials"),
             (3400, 3600, "Industrials"), (3570, 3580, "Information Technology"), (3600, 3700, "Information Technology"),
             (3700, 3800, "Industrials"), (3710, 3720, "Consumer Discretionary"), (3800, 3900, "Information Technology"),
             (3840, 3860, "Health Care"), (3900, 4000, "Consumer Discretionary"), (4000, 4800, "Industrials"),
             (4800, 4900, "Communication Services"), (4900, 5000, "Utilities"), (4920, 4925, "Energy"),
             (5000, 5200, "Industrials"), (5120, 5130, "Health Care"), (5140, 5150, "Consumer Staples"),
             (5200, 6000, "Consumer Discretionary"), (5400, 5500, "Consumer Staples"), (5910, 5920, "Consumer Staples"),
             (6000, 6800, "Financials"), (6798, 6799, "Real Estate"), (6500, 6600, "Real Estate"),
             (7000, 7370, "Consumer Discretionary"), (7310, 7320, "Communication Services"),
             (7370, 7380, "Information Technology"), (7380, 8000, "Industrials"), (7800, 8000, "Communication Services"),
             (8000, 8100, "Health Care"), (8100, 9000, "Industrials")]
    hits = [(b - a, s) for a, b, s in table if a <= n < b]
    return min(hits)[1] if hits else "Unknown"  # khoảng hẹp nhất thắng


def build_announcements():
    issuers = pd.read_parquet(v2_dir() / "issuers.parquet")
    ciks = sorted(issuers["cik"].astype(int).unique())
    print(f"SEC submissions: {len(ciks)} CIK", flush=True)
    with ThreadPoolExecutor(6) as pool:
        docs = dict(zip(ciks, pool.map(_submissions, ciks)))
    rows = [(r.symbol, r.cik, *row) for r in issuers.itertuples() for row in docs[int(r.cik)]["rows"]]
    df = pd.DataFrame(rows, columns=["symbol", "cik", "filed", "accepted", "items", "accession"])
    df["filed"] = pd.to_datetime(df["filed"]).astype("datetime64[us]")
    df = df.sort_values(["symbol", "filed", "accepted"]).drop_duplicates(["symbol", "filed"])
    df.to_parquet(v2_dir() / "announcements.parquet", index=False)
    membership = pd.read_parquet(v2_dir() / "membership.parquet")
    sic = {s: next((docs[c]["sic"] for c in sorted(g["cik"].astype(int), reverse=True) if docs[c]["sic"]), None)
           for s, g in issuers.groupby("symbol")}
    unknown = membership["sector"] == "Unknown"
    membership.loc[unknown, "sector"] = [sic_sector(sic[s]) if sic.get(s) else "Unknown"
                                         for s in membership.loc[unknown, "symbol"]]
    membership.to_parquet(v2_dir() / "membership.parquet", index=False)
    print(len(df), "lần công bố;", df["symbol"].nunique(), "mã; ngành Unknown còn", int((membership.sector == "Unknown").sum()))


if __name__ == "__main__":
    {"universe": build_universe, "prices": build_prices, "check": price_check,
     "fundamentals": build_fundamentals, "announcements": build_announcements}[sys.argv[1]]()
