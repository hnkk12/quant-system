"""SEC companyfacts -> bảng fundamentals point-in-time: mỗi (symbol, period_end, field) chỉ giữ bản công bố đầu tiên.

Cần biến môi trường SEC_CONTACT_EMAIL (SEC đòi liên hệ trong User-Agent); giá trị không được ghi ra đâu cả.
"""
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd

from . import class_shares, fetch
from .config import load_config
from .schema import FUNDAMENTAL_FLOW

FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
TICKERS = "https://www.sec.gov/files/company_tickers.json"

# field -> tag theo thứ tự ưu tiên (chỉ phân định khi cùng ngày nộp)
FLOW_TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense", "SalesRevenueGoodsNet", "SalesRevenueServicesNet",
                "RegulatedAndUnregulatedOperatingRevenue"],
    "gross_profit": ["GrossProfit"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment",
              "PaymentsToAcquireOilAndGasPropertyAndEquipment"],
}
INSTANT_TAGS = {
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "total_assets": ["Assets"],
}
SHARE_TAGS = [("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding"),
              ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
              ("us-gaap", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted")]
COLUMNS = ["symbol", "period_end", "filed", "field", "value"]


def user_agent():
    email = os.environ.get("SEC_CONTACT_EMAIL")
    if not email:
        raise RuntimeError("Thiếu SEC_CONTACT_EMAIL: đặt biến này rồi chạy lại `run.py update` để tải SEC")
    return f"{fetch.USER_AGENT} {email}"


def _get(rel, url, refresh=True):
    if fetch.is_fresh(rel, refresh):
        return json.loads(gzip.decompress((fetch.raw_dir() / rel).read_bytes()))
    content = fetch.get(url, per_second=load_config("data")["sec"]["max_requests_per_second"],
                        user_agent=user_agent())
    content = content or b"{}"
    fetch.save(rel, gzip.compress(content, 5), url)
    return json.loads(content)


def current_ciks():
    out = {}
    for v in _get("sec/company_tickers.json.gz", TICKERS).values():
        out.setdefault(v["ticker"].upper(), v["cik_str"])
    return out


def _facts(docs, taxonomy, tag, unit):
    rows = [r for d in docs for r in d.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    for c in ["start", "end", "filed"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[us]")
    return df.dropna(subset=["end", "filed", "val"])


def _first(df, keys):
    """Bản công bố đầu tiên; cùng ngày nộp thì theo prio."""
    return df.sort_values(["filed", "prio"], kind="stable").drop_duplicates(keys)


def quarterly(periods):
    """periods: start, end, filed, val, prio (mỗi (start, end) một dòng) -> giá trị riêng từng quý: end, filed, val.

    Ba cách, chọn bản có ngày nộp sớm nhất: quý công bố trực tiếp; hiệu hai số lũy kế cùng ngày bắt đầu;
    số lũy kế trừ các quý rời nằm trong nó.
    """
    p = periods.assign(days=(periods["end"] - periods["start"]).dt.days)
    direct = p[p["days"].between(70, 120)].assign(rank=0)

    pairs = p.merge(p, on="start", suffixes=("", "_prev"))
    pairs = pairs[(pairs["end"] - pairs["end_prev"]).dt.days.between(70, 120)]
    diff = pd.DataFrame({"end": pairs["end"], "val": pairs["val"] - pairs["val_prev"],
                         "filed": pairs[["filed", "filed_prev"]].max(axis=1), "prio": pairs["prio"], "rank": 1})

    rows = []
    quarters = _first(direct, ["end"]).sort_values("end")
    for r in p[p["days"].between(250, 380)].itertuples():
        inside = quarters[(quarters["start"] >= r.start - pd.Timedelta(days=7))
                          & (quarters["end"] < r.end - pd.Timedelta(days=60))]
        if len(inside) == 3 and (r.end - inside["end"].max()).days <= 120:
            rows.append((r.end, r.val - inside["val"].sum(), max(r.filed, inside["filed"].max()), r.prio, 2))
    rest = pd.DataFrame(rows, columns=["end", "val", "filed", "prio", "rank"])

    parts = [d[["end", "filed", "val", "prio", "rank"]] for d in (direct, diff, rest) if len(d)]
    if not parts:
        return pd.DataFrame(columns=["end", "filed", "val"])
    out = pd.concat(parts, ignore_index=True).sort_values(["filed", "rank", "prio"], kind="stable")
    return out.drop_duplicates("end")[["end", "filed", "val"]].sort_values("end")


def _flow(docs, tags):
    frames = []
    for prio, tag in enumerate(tags):
        df = _facts(docs, "us-gaap", tag, "USD")
        if df is not None and "start" in df:
            frames.append(df.dropna(subset=["start"])[["start", "end", "filed", "val"]].assign(prio=prio))
    if not frames:
        return None
    # tách quý trong từng tag trước, rồi mới trộn các tag (để tách được khi công ty đổi tag giữa năm)
    candidates = [quarterly(_first(f, ["start", "end"])).assign(prio=f["prio"].iloc[0]) for f in frames]
    mixed = quarterly(_first(pd.concat(frames), ["start", "end"])).assign(prio=len(tags))
    parts = [c for c in [*candidates, mixed] if len(c)]
    return _first(pd.concat(parts), ["end"]) if parts else None


def _instant(docs, tags):
    frames = [df[["end", "filed", "val"]].assign(prio=prio) for prio, tag in enumerate(tags)
              if (df := _facts(docs, "us-gaap", tag, "USD")) is not None]
    return _first(pd.concat(frames), ["end"]) if frames else None


def real_split(ratio):
    # tỷ số lẻ dưới 0.5 là gộp cổ phiếu thật (WTW 2016: 0.3775)
    return ratio < 0.5 or any(abs(x - round(x)) < 1e-6 for x in (ratio * 20, 1 / ratio))


def fix_units(df):
    """Hồ sơ ghi lệch đơn vị 1.000 hoặc 1.000.000 lần: đưa về theo trung vị các số đã nộp tới ngày đó."""
    df = df.sort_values("filed", kind="stable").reset_index(drop=True)
    # số từ 10 triệu trở lên làm chuẩn nếu có: nhiều công ty ghi cả chuỗi theo nghìn (COP), trung vị chung sẽ sai
    def reference_at(day):
        past = df.loc[df["filed"] <= day, "val"]
        large = past[past.between(1e7, 5e10)]  # ngoài 5e10 chắc chắn lệch đơn vị; BRK (1,6 triệu) không có số nào
        use = large if len(large) >= 0.2 * len(past) else past
        return use.quantile(0.5, interpolation="lower")  # trung vị là một số có thật, không lấy trung bình hai số

    reference = {day: reference_at(day) for day in df["filed"].unique()}
    ratio = df["val"] / df["filed"].map(reference)
    val = df["val"].astype(float)
    for unit in (1e3, 1e6):
        val = val.mask(ratio.between(unit / 3, unit * 3), df["val"] / unit)
        val = val.mask(ratio.between(1 / unit / 3, 3 / unit), df["val"] * unit)
    return df.assign(val=val)


def drop_outliers(df):
    """Trong cùng một hồ sơ, bỏ số lệch hơn 4 lần so với trung vị của hồ sơ (gõ sót chữ số)."""
    ratio = df["val"] / df.groupby("filed")["val"].transform("median")
    return df[ratio.between(0.25, 4)]


def _shares(docs, splits, equivalent=None, by_class=None):
    """Số cổ phiếu trên cơ sở tại period_end. Mỗi ngày nộp chỉ lấy tag ưu tiên nhất.

    by_class: bảng end, filed, val từ class_shares; có thì dùng riêng nó (số companyfacts của mã đó khác cơ sở).
    """
    frames = [df[["end", "filed", "val"]].assign(prio=prio) for prio, (tax, tag) in enumerate(SHARE_TAGS)
              if (not equivalent or tag == equivalent["tag"])
              and (df := _facts(docs, tax, tag, "shares")) is not None]
    if by_class is not None and len(by_class):
        frames = [by_class.assign(prio=0)]
    if not frames:
        return None
    df = pd.concat(frames)
    df = fix_units(df[df["val"] > 0])
    df = drop_outliers(df[df["val"] > 1e5])
    if equivalent:
        df = df.assign(val=df["val"] * equivalent["multiplier"])
    df = df[df["prio"] == df.groupby("filed")["prio"].transform("min")]
    df = _first(df.sort_values("val", ascending=False), ["end"])
    df["val"] = df["val"].astype(float)
    # báo cáo nộp sau split đã quy đổi số cũ theo split: đưa về lại cơ sở tại period_end
    for day, ratio in zip(splits["date"], splits["ratio"]):
        if not real_split(ratio):
            continue  # tỷ số lẻ là spin-off Yahoo ghi như split; công ty không quy đổi số cổ phiếu
        df.loc[(df["end"] < day) & (df["filed"] >= day), "val"] /= ratio
    return df


def extract(docs, symbol, splits, by_class=None):
    """docs: danh sách companyfacts (một công ty có thể đổi CIK)."""
    out = {f: _flow(docs, tags) for f, tags in FLOW_TAGS.items()}
    cost = out.pop("cost_of_revenue")
    if cost is not None and out["revenue"] is not None:
        d = out["revenue"].merge(cost, on="end", suffixes=("", "_c"))
        d = pd.DataFrame({"end": d["end"], "val": d["val"] - d["val_c"],
                          "filed": d[["filed", "filed_c"]].max(axis=1), "prio": 1})
        have = out["gross_profit"]
        out["gross_profit"] = d if have is None else _first(pd.concat([have.assign(prio=0), d]), ["end"])
    for f, tags in INSTANT_TAGS.items():
        out[f] = _instant(docs, tags)
    out["shares_outstanding"] = _shares(docs, splits, load_config("data")["shares_equivalent"].get(symbol),
                                        by_class)
    frames = [pd.DataFrame({"symbol": symbol, "period_end": d["end"], "filed": d["filed"], "field": f,
                            "value": d["val"].astype(float)}) for f, d in out.items() if d is not None and len(d)]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df.loc[df["field"] == "capex", "value"] = df["value"].abs()
    return df[(df["filed"] > df["period_end"] - pd.Timedelta(days=1))]


def _path(cik):
    return f"sec/facts/{cik:010d}.json.gz", FACTS.format(cik)


def _one(job):
    """Chạy trong tiến trình con: chỉ đọc file đã tải."""
    symbol, ciks, splits, by_class = job
    docs = [json.loads(gzip.decompress((fetch.raw_dir() / _path(c)[0]).read_bytes())) for c in ciks]
    return extract(docs, symbol, splits, by_class)


def wanted_ciks(ciks, symbols):
    """{mã: [CIK]}: từ Wikipedia, mã thiếu thì lấy CIK hiện tại của SEC."""
    current = current_ciks()
    return {s: sorted(ciks.get(s) or ({current[s]} if s in current else set())) for s in symbols}


def issuer_table(ciks, symbols):
    """Bảng symbol, cik, issuer: gộp các mã có chung ít nhất một CIK."""
    want = wanted_ciks(ciks, symbols)
    group = {}  # cik -> issuer
    for cs in want.values():
        if cs:
            old = {group.get(c, c) for c in cs}
            new = min(old)
            group.update({c: new for c, g in group.items() if g in old})
            group.update({c: new for c in cs})
    rows = [(s, c, group[c]) for s, cs in sorted(want.items()) for c in cs]
    return pd.DataFrame(rows, columns=["symbol", "cik", "issuer"])


def build(ciks, splits, symbols):
    """ciks: {symbol: {cik}} từ Wikipedia; mã thiếu thì lấy CIK hiện tại của SEC. Trả (bảng, mã không có số liệu)."""
    want = wanted_ciks(ciks, symbols)
    every = sorted({c for v in want.values() for c in v})
    print(f"SEC: {len(every)} CIK", flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda c: _get(*_path(c), refresh=False) and None, every))
    start = pd.Timestamp(load_config("data")["start"]["fundamentals"])
    rules = load_config("data")["shares_by_class"]
    first = load_config("data")["start"]["fundamentals"]
    by_class = {s: class_shares.shares(sorted({*want[s], *rules[s].get("ciks", [])}), rules[s], user_agent(), str(first))
                for s in symbols if s in rules and want[s]}
    print(f"SEC: số cổ phiếu theo hạng cho {', '.join(by_class) or 'không mã nào'}", flush=True)
    jobs = [(s, want[s], splits[splits["symbol"] == s], by_class.get(s)) for s in symbols]
    os.environ["OMP_NUM_THREADS"] = "1"  # tối đa 3 tiến trình, mỗi tiến trình 1 luồng (máy 16 GB)
    with ProcessPoolExecutor(min(3, os.cpu_count() or 2)) as pool:
        results = list(pool.map(_one, jobs, chunksize=4))
    frames, missing = [], []
    for symbol, df in zip(symbols, results):
        df = df[df["period_end"] >= start]
        if df.empty:
            missing.append(symbol)
        else:
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.astype({"period_end": "datetime64[us]", "filed": "datetime64[us]"})
    assert set(FUNDAMENTAL_FLOW) <= set(df["field"])
    return df.sort_values(["symbol", "period_end", "field"]).reset_index(drop=True), missing
