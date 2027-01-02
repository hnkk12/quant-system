"""Công cụ: kiểm từng nhảy giá crypto chưa có kết luận bằng bằng chứng, ghi thêm vào data/reviewed.csv.

Chạy tay: `python -m data.review_crypto`. `run.py update` không tự chấp nhận trường hợp mới.
Kết luận `that` khi có một trong: futures Binance cùng ngày cùng chiều; sàn Coinbase cùng ngày cùng chiều;
biến động hình thành từ giao dịch liên tục trong ngày (nến 1 giờ). Còn lại in ra để kiểm tay.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import crypto, fetch, io, quality
from .config import load_config

COINBASE = "https://api.exchange.coinbase.com/products/{}-USD/candles"


def _agrees(a, b):
    return a * b > 0 and abs(a - b) <= max(0.15, 0.25 * abs(a))


def _futures(case, futures):
    g = futures.get(case.symbol)
    if g is None or case.date not in g.index or pd.isna(g.at[case.date, "ret"]):
        return None
    r = g.at[case.date, "ret"]
    return f"futures Binance cùng ngày {r:+.1%}" if _agrees(case.ret, r) else None


def _coinbase(case):
    base = case.symbol.removesuffix("USDT")
    rel = f"coinbase/{base}-{case.date:%Y%m%d}.json"
    if not fetch.is_fresh(rel, False):
        url = (f"{COINBASE.format(base)}?granularity=86400&start={case.date - pd.Timedelta(days=1):%Y-%m-%d}"
               f"&end={case.date:%Y-%m-%d}")
        try:
            content = fetch.get(url, per_second=5, tries=3)  # None: Coinbase không niêm yết
        except RuntimeError:
            return None
        fetch.save(rel, content or b"[]", url)
    rows = json.loads((fetch.raw_dir() / rel).read_bytes())
    if not isinstance(rows, list) or len(rows) < 2:
        return None
    close = {r[0]: r[4] for r in rows}
    t = sorted(close)
    r = close[t[-1]] / close[t[0]] - 1
    return f"Coinbase (sàn độc lập) cùng ngày {r:+.1%}" if _agrees(case.ret, r) else None


def _hourly(case):
    rel = f"binance/hourly/{case.symbol}-{case.date:%Y%m%d}.json"
    start = int(case.date.timestamp() * 1000)
    renamed = {e["new_symbol"]: e["symbol"] for e in load_config("data")["crypto_new_token"]}
    symbol = renamed.get(case.symbol, case.symbol)
    url = f"{crypto.SPOT_REST}?symbol={symbol}&interval=1h&startTime={start}&limit=24"
    try:
        path = fetch.fetch(rel, url, tries=3)
    except RuntimeError:
        return None
    k = pd.DataFrame(json.loads(path.read_bytes()) if path else [])
    if k.empty:
        return None
    o, c, trades = k[1].astype(float), k[4].astype(float), k[8].astype(int)
    active = int((trades > 0).sum())
    biggest = (c / o - 1).abs().max()
    if active >= 20 and trades.sum() >= 5000:
        return (f"nến 1h Binance: {active}/24 giờ có giao dịch, {int(trades.sum()):,} lệnh, giờ biến động mạnh nhất "
                f"{biggest:.0%} (cùng sàn, không phải nguồn độc lập)")
    return None


def main():
    reviewed = quality.load_reviewed()
    futures = {}
    for s, g in io.read_table("crypto_futures", include_holdout=True).groupby("symbol"):
        g = g.set_index("date")
        futures[s] = g.assign(ret=g["close"].pct_change())
    cases = []
    for table in ["crypto_spot", "crypto_futures"]:
        df = io.read_table(table, include_holdout=True)
        found = quality.unreviewed(quality.jumps(df, table, 0.5), reviewed)
        d = df.sort_values(["symbol", "date"])
        d = d.assign(ret=d.groupby("symbol")["adj_close"].pct_change())
        cases.append(found.merge(d[["symbol", "date", "ret"]], on=["symbol", "date"]))
    cases = pd.concat(cases, ignore_index=True)

    def one(case):
        why = None
        if case.table == "crypto_spot":
            why = _futures(case, futures)
        why = why or _coinbase(case) or _hourly(case)
        return ("jump", case.table, case.symbol, case.date, "that", f"{case.ret:+.1%}; {why}") if why else case

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, cases.itertuples(index=False)))
    done = [r for r in results if isinstance(r, tuple) and len(r) == 6 and r[0] == "jump"]
    rows = pd.DataFrame(done, columns=reviewed.columns)
    out = pd.concat([reviewed, rows]).sort_values(["table", "symbol", "date", "gate"])
    out.to_csv(quality.REVIEWED, index=False, date_format="%Y-%m-%d")
    left = [r for r in results if not (isinstance(r, tuple) and len(r) == 6 and r[0] == "jump")]
    print(f"{len(cases)} trường hợp, kết luận được {len(done)}, còn {len(left)} cần kiểm tay:")
    for r in left:
        print(f"  {r.table} {r.symbol} {r.date:%Y-%m-%d} {r.ret:+.1%}")


if __name__ == "__main__":
    main()
