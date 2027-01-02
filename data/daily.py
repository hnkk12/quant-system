"""Cập nhật nhanh bảng stocks_v2 cho `run.py daily`: nối giá mới, và mỗi tuần một lần tải hồ sơ SEC mới.

Không dựng lại lịch sử. Giá mới được nối bằng ngày trùng nhau; lệch mà không có lần chia tách nào giải thích thì bỏ mã đó
trong hôm nay và báo ra, không tự sửa.
"""
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

from features import events_v2

from . import class_shares, download, fetch, fundamentals, stocks_v2
from .config import cache_dir, load_config
from .insider import v2_dir

OVERLAP_DAYS = 20
TOLERANCE = 0.002
CLOSE_UTC = 21.5         # 16:30 New York giờ mùa đông: trước giờ này nến hôm nay chưa chốt
FILING_AGE = 75          # ngày: hồ sơ gần nhất cũ hơn thì hỏi lại SEC
PRICE = ["open", "high", "low", "close"]


def _read(name):
    return pd.read_parquet(v2_dir() / f"{name}.parquet")


def _write(df, name):
    tmp = v2_dir() / f"{name}.parquet.part"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, v2_dir() / f"{name}.parquet")


def last_closed(now=None):
    """Ngày gần nhất mà phiên Mỹ chắc chắn đã đóng."""
    now = now or pd.Timestamp.now("UTC").tz_localize(None)
    day = now.normalize()
    return day if now.hour + now.minute / 60 >= CLOSE_UTC else day - pd.Timedelta(days=1)


def splice(old, new, splits):
    """Nối giá mới vào lịch sử một mã. Trả (bảng đã nối, None) hoặc (bảng cũ, lý do bỏ)."""
    both = old.merge(new, on="date", suffixes=("", "_new"))
    if both.empty:
        return old, "không có ngày trùng"
    fresh = new[new["date"] > old["date"].max()]
    ratio = float((both["close_new"] / both["close"]).median())
    old = old.copy()
    if abs(ratio - 1) > TOLERANCE:
        recent = splits[splits["date"] > both["date"].min()]
        if not len(recent) or abs(ratio * recent["ratio"].prod() - 1) > 0.02:
            return old, f"giá trùng ngày lệch {ratio:.3f} lần, không có chia tách giải thích"
        old[PRICE] *= ratio
        old["volume"] /= ratio
    # cổ tức mới làm giá điều chỉnh của mọi ngày cũ nhỏ đi cùng một tỷ lệ
    at = both.sort_values("date").iloc[-1]
    old["adj_close"] *= at["adj_close_new"] / at["adj_close"]
    return pd.concat([old, fresh], ignore_index=True), None


def _yahoo(symbols, start):
    yf.set_tz_cache_location(str(cache_dir() / "yfinance"))
    out, end = {}, last_closed()
    for i in range(0, len(symbols), 100):
        batch = symbols[i:i + 100]
        data = yf.download(batch, start=start.date().isoformat(), end=(end + pd.Timedelta(days=1)).date().isoformat(),
                           auto_adjust=False, actions=True, group_by="ticker", threads=8, progress=False)
        for s in batch:
            if s in data.columns.get_level_values(0):
                p, sp = download.parse_yahoo(data[s], s)
                p = p[p["date"] <= end]
                if len(p):
                    out[s] = p, sp
    return out


def members_now():
    m = _read("membership")
    return sorted(m.loc[m["end_date"].isna(), "symbol"].unique())


def prices(download_fn=_yahoo):
    """Nối giá của thành viên hiện tại và mốc. Trả {last, added, skipped}."""
    old, bench, splits = _read("prices"), _read("benchmark"), _read("splits")
    name = load_config("strategy")["stocks"]["benchmark"]
    last, ends = bench["date"].max(), old.groupby("symbol")["date"].max()
    symbols = [s for s in members_now() if s in ends.index]
    behind = [s for s in symbols if last - pd.Timedelta(days=OVERLAP_DAYS) < ends[s] < last]
    if last >= last_closed():  # mốc đã đủ: chỉ vá những mã bị hụt vài phiên
        symbols = behind
        if not symbols:
            return {"last": last, "added": 0, "skipped": {}}
    start = min([last, *ends[behind]]) - pd.Timedelta(days=OVERLAP_DAYS)
    new = download_fn([*symbols, name], start)
    if name not in new:
        raise RuntimeError("Yahoo không trả giá S&P 500, chưa cập nhật gì")
    skipped, parts, extra = {}, [old[~old["symbol"].isin(symbols)]], []
    for s, g in old[old["symbol"].isin(symbols)].groupby("symbol", sort=False):
        if s not in new:
            skipped[s] = "Yahoo không trả giá"
            parts.append(g)
            continue
        joined, why = splice(g, new[s][0], new[s][1])
        parts.append(joined)
        if why:
            skipped[s] = why
        else:
            extra.append(new[s][1])
    if len(skipped) > max(5, 0.1 * len(symbols)):
        raise RuntimeError(f"{len(skipped)}/{len(symbols)} mã không nối được giá, chưa ghi gì")
    joined, why = splice(bench, new[name][0], new[name][1])
    if why:
        raise RuntimeError(f"mốc {name}: {why}")
    table = pd.concat(parts, ignore_index=True)[old.columns]
    found = pd.concat([splits, *extra], ignore_index=True).drop_duplicates(["date", "symbol"], keep="first")
    _write(table, "prices")
    _write(found.sort_values(["date", "symbol"]).reset_index(drop=True), "splits")
    _write(joined[bench.columns], "benchmark")
    return {"last": joined["date"].max(), "added": len(table) - len(old), "skipped": skipped}


def _new_announcements(cik, agent):
    """Gộp các 8-K mục 2.02 gần đây vào bản rút gọn đã lưu."""
    rel = f"sec_submissions_v2/{cik:010d}.json.gz"
    path = fetch.raw_dir() / rel
    if not path.exists() or fetch.is_fresh(rel, True):
        return
    url = class_shares.SUBMISSIONS + f"CIK{cik:010d}.json"
    content = class_shares._download(url, agent)
    if not content:
        return
    old, b = json.loads(gzip.decompress(path.read_bytes())), json.loads(content)["filings"]["recent"]
    have = {r[3] for r in old["rows"]}
    for form, *row in zip(b["form"], b["filingDate"], b["acceptanceDateTime"], b["items"], b["accessionNumber"]):
        if form == "8-K" and "2.02" in row[2].split(",") and row[3] not in have:
            old["rows"].append(row)
    fetch.save(rel, gzip.compress(json.dumps(old).encode(), 5), url)


def filings():
    """Hồ sơ SEC mới của các công ty đã tới kỳ nộp, rồi tính lại vốn hóa và sự kiện cho ngày cuối. Trả số mã được hỏi lại."""
    agent = fundamentals.user_agent()
    table, eps, issuers, splits = _read("fundamentals"), _read("eps"), _read("issuers"), _read("splits")
    price, bench = _read("prices"), _read("benchmark")
    last = bench["date"].max()
    now = set(members_now())
    newest = table[table["symbol"].isin(now)].groupby("symbol")["filed"].max()
    due = sorted(newest[(last - newest).dt.days > FILING_AGE].index)
    want = {s: sorted(g["cik"].astype(int)) for s, g in issuers[issuers["symbol"].isin(now)].groupby("symbol")}
    due = [s for s in due if s in want]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda c: fundamentals._get(*fundamentals._path(c), refresh=True) and None,
                      sorted({c for s in due for c in want[s]})))
        list(pool.map(lambda c: _new_announcements(c, agent), sorted({c for s in now if s in want for c in want[s]})))
    rules = load_config("data")["shares_by_class"]
    fresh_t, fresh_e = [], []
    for s in due:
        by = class_shares.shares(sorted({*want[s], *rules[s].get("ciks", [])}), rules[s], agent, "2009-01-01") if s in rules else None
        t, e = stocks_v2._facts_of((s, want[s], splits[splits["symbol"] == s], by))
        t = t[t["period_end"] >= "2007-01-01"].astype({"period_end": "datetime64[us]", "filed": "datetime64[us]"})
        if len(t) >= 0.9 * (table["symbol"] == s).sum():  # SEC trả thiếu thì giữ bản cũ
            fresh_t.append(t)
            if e is not None:
                fresh_e.append(e)
    if fresh_t:
        t, done = pd.concat(fresh_t), {s for x in fresh_t for s in x["symbol"].unique()}
        t = stocks_v2.quality.apply_reviewed(t, "fundamentals", stocks_v2.quality.load_reviewed())
        table = pd.concat([table[~table["symbol"].isin(done)], t]).sort_values(["symbol", "period_end", "field"]).reset_index(drop=True)
        _write(table, "fundamentals")
        if fresh_e:
            e = pd.concat(fresh_e)
            eps = pd.concat([eps[~eps["symbol"].isin(set(e["symbol"]))], e]).sort_values(["symbol", "period_end"])
            _write(eps.reset_index(drop=True), "eps")
    rows = [(r.symbol, r.cik, *row) for r in issuers.itertuples()
            if (p := fetch.raw_dir() / f"sec_submissions_v2/{int(r.cik):010d}.json.gz").exists()
            for row in json.loads(gzip.decompress(p.read_bytes()))["rows"]]
    news = pd.DataFrame(rows, columns=["symbol", "cik", "filed", "accepted", "items", "accession"])
    news["filed"] = pd.to_datetime(news["filed"]).astype("datetime64[us]")
    _write(news.sort_values(["symbol", "filed", "accepted"]).drop_duplicates(["symbol", "filed"]).reset_index(drop=True), "announcements")
    snapshot(table, eps, issuers, splits, price, bench, last)
    return len(due)


def snapshot(table, eps, issuers, splits, price, bench, last):
    """Thêm một dòng vốn hóa và sự kiện cho ngày `last` (thay dòng cùng ngày nếu có)."""
    cut = price[price["date"] > last - pd.Timedelta(days=1500)]
    mcap = events_v2.market_caps(table, cut, splits, [last])
    if mcap["market_cap"].notna().sum() < 400:
        raise RuntimeError(f"chỉ {mcap['market_cap'].notna().sum()} mã có vốn hóa ngày {last:%d/%m/%Y}, không ghi")
    old = _read("mcap")
    _write(pd.concat([old[old["date"] != last], mcap], ignore_index=True), "mcap")
    x = events_v2.build(_read("membership"), cut, bench, splits, table, eps, issuers, _read("insider_trades"),
                        _read("announcements"), pd.DatetimeIndex([last]), _read("mcap"))
    old = _read("features_new")
    _write(pd.concat([old[old["date"] != last], x], ignore_index=True), "features_new")


def ages(last):
    """Tuổi (ngày) của từng nguồn, để trang báo cáo cảnh báo."""
    f, a, i, m = _read("fundamentals"), _read("announcements"), _read("insider_trades"), _read("membership")
    changed = pd.concat([m["start_date"], m["end_date"]]).max()
    return {"báo cáo tài chính": (last - f["filed"].max()).days, "công bố kết quả": (last - a["filed"].max()).days,
            "giao dịch nội bộ": (last - i["filed"].max()).days, "danh sách S&P 500": (last - changed).days,
            "vốn hóa": (last - _read("mcap")["date"].max()).days}
