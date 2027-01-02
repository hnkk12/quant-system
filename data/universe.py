"""Vũ trụ theo ngày: thành viên S&P 500 (kèm ngành, CIK) và top crypto theo giá trị giao dịch.

Nguồn chính: github.com/fja05680/sp500 (khoảng thành viên + danh sách đổi mã).
Nguồn đối chiếu, ngành GICS và CIK: các bản sửa cũ của trang Wikipedia "List of S&P 500 companies".
"""
import io
import json
import re

import pandas as pd

from . import fetch
from .config import load_config

GITHUB = "https://raw.githubusercontent.com/fja05680/sp500/master/"
WIKI = "https://en.wikipedia.org/w/"
PAGE = "List_of_S%26P_500_companies"
SECTORS = ["Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials",
           "Health Care", "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities",
           "Telecommunication Services"]


def crypto_universe(prices, cfg):
    """date, symbol, dollar_volume, rank: top_n theo giá trị giao dịch TB cửa sổ tại từng ngày, chỉ dùng <= date."""
    p = prices.sort_values(["symbol", "date"])
    value = p.set_index("date").assign(v=lambda d: d["close"] * d["volume"])
    parts = []
    for symbol, g in value.groupby("symbol", sort=False):
        adv = g["v"].rolling(f"{cfg['volume_window_days']}D").sum() / cfg["volume_window_days"]
        age = (g.index - g.index[0]).days
        parts.append(pd.DataFrame({"date": g.index, "symbol": symbol, "dollar_volume": adv.to_numpy()})[age > cfg["min_listing_days"]])
    df = pd.concat(parts, ignore_index=True)
    df["rank"] = df.groupby("date")["dollar_volume"].rank(ascending=False, method="first").astype(int)
    return df[df["rank"] <= cfg["top_n"]].sort_values(["date", "rank"]).reset_index(drop=True)


def _norm(ticker):
    return ticker.strip().upper().replace(".", "-")


def parse_wiki(text):
    """Bảng thành viên trong wikitext: symbol, sector, cik (cik có thể NaN)."""
    start = text.find("wikitable")
    table = text[start:text.find("\n|}", start)]
    rows = []
    for row in re.split(r"\n\|-", table)[1:]:
        m = re.search(r"\{\{\s*(?:NyseSymbol|NasdaqSymbol|NYSE American|BZX link|nyse|nasdaq|cboe)[^|{}]*\|\s*([A-Za-z.\-]+)", row, re.I)
        if not m:
            m = re.search(r"^\s*\|?\s*\[https?://[^\s\]]+\s+([A-Z][A-Z.\-]{0,5})\]", row.lstrip("\n"))
        if not m:
            continue
        sector = next((s for s in SECTORS if re.search(r"(\||\[\[)\s*" + s, row)), None)
        cik = re.findall(r"(?<![\d=/])(0\d{9}|\d{10})(?!\d)", row) or re.findall(r"\|\|\s*(\d{4,7})\s*(?:\|\||\n|$)", row)
        rows.append((_norm(m.group(1)), sector, int(cik[-1]) if cik else None))
    return pd.DataFrame(rows, columns=["symbol", "sector", "cik"])


def wiki_snapshots():
    """{ngày: bảng}, mỗi nửa năm một bản từ 2016; bản cuối là trang hiện tại."""
    dates = [d for d in pd.date_range("2016-01-01", fetch.today(), freq="6MS")] + [pd.Timestamp(fetch.today())]
    out = {}
    for d in dates:
        day = d.strftime("%Y-%m-%d")
        meta = fetch.fetch(f"wikipedia/{day}.rev.json",
                           f"{WIKI}api.php?action=query&prop=revisions&titles={PAGE}&rvlimit=1"
                           f"&rvstart={day}T00:00:00Z&rvprop=ids|timestamp&format=json", per_second=2)
        rev = next(iter(json.loads(meta.read_bytes())["query"]["pages"].values()))["revisions"][0]["revid"]
        path = fetch.fetch(f"wikipedia/{rev}.txt", f"{WIKI}index.php?title={PAGE}&oldid={rev}&action=raw", per_second=2)
        table = parse_wiki(path.read_text(encoding="utf-8"))
        if not 480 <= len(table) <= 520:
            raise RuntimeError(f"Wikipedia {day}: đọc được {len(table)} mã, định dạng bảng lạ (oldid={rev})")
        out[d] = table
    return out


def sources():
    iv = fetch.fetch("sp500/intervals.csv", GITHUB + "S%26P%20500%20Ticker%20Intervals.csv", refresh=True)
    ch = fetch.fetch("sp500/changes.csv", GITHUB + "inputs/sp500_changes.csv", refresh=True)
    return (pd.read_csv(iv, parse_dates=["start_date", "end_date"], keep_default_na=False, na_values=[""]),
            pd.read_csv(ch, parse_dates=["date"], keep_default_na=False, na_values=[""]))


def rename_map(changes):
    """[(ngày, mã cũ, mã mới)] từ các dòng remove có reason=rename."""
    r = changes[(changes["reason"] == "rename") & (changes["action"] == "remove") & changes["related"].notna()]
    return sorted((d, _norm(old), _norm(str(new).split()[0].split(";")[0])) for d, old, new in
                  zip(r["date"], r["ticker"], r["related"]))


def current_symbol(symbol, after, renames):
    """Theo chuỗi đổi mã xảy ra từ ngày `after` trở đi (mã cũ bị dùng lại sau đó không bị nối nhầm)."""
    for _ in range(10):
        step = next(((d, new) for d, old, new in renames if old == symbol and d >= after), None)
        if step is None:
            return symbol
        after, symbol = step
    raise RuntimeError(f"Chuỗi đổi mã lặp ở {symbol}")


def build_intervals(intervals, renames, since):
    """Khoảng thành viên từ `since`, quy mọi mã cũ của cùng công ty về mã hiện tại.

    Trả symbol (mã hiện tại), ticker (mã lúc đó), company, start_date, end_date.
    """
    iv = intervals[intervals["end_date"].isna() | (intervals["end_date"] > since)].copy()
    iv["ticker"] = iv["ticker"].map(_norm)
    iv["symbol"] = [t if pd.isna(e) else current_symbol(t, e, renames)
                    for t, e in zip(iv["ticker"], iv["end_date"])]
    return iv[["symbol", "ticker", "company", "start_date", "end_date"]].sort_values(["symbol", "start_date"])


def apply_overrides(iv, overrides):
    """Tách khoảng tại `before`; phần trước mốc gán cho `symbol`."""
    rows = iv.to_dict("records")
    for o in overrides:
        cut, out = pd.Timestamp(o["before"]), []
        for r in rows:
            if r["ticker"] != o["ticker"] or r["start_date"] >= cut:
                out.append(r)
                continue
            whole = pd.notna(r["end_date"]) and r["end_date"] <= cut
            out.append({**r, "symbol": o["symbol"], "end_date": r["end_date"] if whole else cut})
            if not whole:
                out.append({**r, "start_date": cut})
        rows = out
    return pd.DataFrame(rows, columns=iv.columns).sort_values(["symbol", "start_date"])


def merge_intervals(iv):
    """Gộp khoảng liền nhau/chồng nhau của cùng symbol."""
    out = []
    for symbol, g in iv.groupby("symbol"):
        cur = None
        for s, e in zip(g["start_date"], g["end_date"]):
            if cur and (pd.isna(cur[2]) or s <= cur[2]):
                cur[2] = pd.NaT if pd.isna(cur[2]) or pd.isna(e) else max(cur[2], e)
            else:
                cur = [symbol, s, e]
                out.append(cur)
    return pd.DataFrame(out, columns=["symbol", "start_date", "end_date"])


def sp500():
    """(membership đúng schema, chi tiết khoảng theo ticker, {symbol: {cik}}, đối chiếu Wikipedia)."""
    cfg = load_config("data")
    since = pd.Timestamp(cfg["start"]["stocks"])
    intervals, changes = sources()
    renames = rename_map(changes)
    detail = apply_overrides(build_intervals(intervals, renames, since), cfg["ticker_overrides"])
    detail = detail[detail["end_date"].isna() | (detail["end_date"] > since)]
    snaps = wiki_snapshots()

    sectors, ciks, checks = {}, {}, []
    for day, table in sorted(snaps.items()):
        active = detail[(detail["start_date"] <= day) & (detail["end_date"].isna() | (day < detail["end_date"]))]
        by_ticker = dict(zip(active["ticker"], active["symbol"]))
        wiki, ours = set(table["symbol"]), set(by_ticker)
        checks.append((day, len(ours), len(wiki), sorted(ours - wiki), sorted(wiki - ours)))
        for t, sector, cik in table.itertuples(index=False):
            symbol = by_ticker.get(t) or current_symbol(t, day, renames)
            if sector:
                sectors[symbol] = "Communication Services" if sector == "Telecommunication Services" else sector
            if pd.notna(cik) and t in by_ticker:
                ciks.setdefault(symbol, set()).add(int(cik))

    sectors = {**cfg["sector_overrides"], **sectors}
    membership = merge_intervals(detail)
    membership["sector"] = membership["symbol"].map(sectors).fillna("Unknown")
    for c in ["start_date", "end_date"]:
        membership[c] = membership[c].astype("datetime64[us]")
    return membership, detail, ciks, checks
