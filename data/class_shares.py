"""Số cổ phiếu của công ty nhiều hạng, đọc từ file XBRL của từng hồ sơ 10-Q/10-K (G1-04).

API companyfacts bỏ mọi số gắn chiều "hạng cổ phiếu", nên V, STZ, BRK-B... không có số nào. Hai cách, khai trong
config `shares_by_class`, đều quy về hạng đang có giá và chỉ dùng số đã nộp:
  weighted: cổ phiếu bình quân pha loãng của hạng đó (đã gồm các hạng khác quy đổi sang nó, theo chính công ty);
  cover:    số cổ phiếu từng hạng ở trang bìa nhân hệ số quy đổi (mặc định 1) rồi cộng.
"""
import gzip
import json
import re
import xml.etree.ElementTree as ET

import pandas as pd

from . import fetch
from .config import load_config

SUBMISSIONS = "https://data.sec.gov/submissions/"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{}/{}/"
FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT")
CLASS_AXIS = "StatementClassOfStockAxis"
WEIGHTED = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
COVER = "EntityCommonStockSharesOutstanding"


def _download(url, agent):
    return fetch.get(url, per_second=load_config("data")["sec"]["max_requests_per_second"], user_agent=agent)


def _cached(rel, url, make, refresh=False):
    """JSON đã rút gọn từ `url`, lưu nén; file đã có thì không tải lại (hồ sơ đã nộp là bất biến)."""
    if fetch.is_fresh(rel, refresh):
        return json.loads(gzip.decompress((fetch.raw_dir() / rel).read_bytes()))
    value = make()
    fetch.save(rel, gzip.compress(json.dumps(value).encode(), 5), url)
    return value


def filings(cik, start, agent):
    """[(accession, ngày nộp, ngày cuối kỳ)] của 10-Q/10-K từ `start`."""
    def page(name):
        url = SUBMISSIONS + name
        return _cached(f"sec/submissions/{name}.gz", url, lambda: json.loads(_download(url, agent)), refresh=True)

    main = page(f"CIK{cik:010d}.json")
    blocks = [main["filings"]["recent"]]
    blocks += [page(f["name"]) for f in main["filings"].get("files", []) if f["filingTo"] >= start]
    out = []
    for b in blocks:
        for accession, form, filed, report in zip(b["accessionNumber"], b["form"], b["filingDate"], b["reportDate"]):
            if form in FORMS and filed >= start and report:
                out.append((accession, filed, report))
    return sorted(set(out), key=lambda x: (x[1], x[0]))


def parse_instance(content):
    """Các số cổ phiếu trong một file XBRL: [{tag, val, start, end, member}] (member None = không chia hạng)."""
    root = ET.fromstring(content)
    contexts = {}
    for c in root.iter("{http://www.xbrl.org/2003/instance}context"):
        dates, members = {}, []
        for node in c.iter():
            name = node.tag.split("}")[-1]
            if name in ("startDate", "endDate", "instant"):
                dates[name] = node.text.strip()
            elif name == "explicitMember":
                members.append((node.get("dimension").split(":")[-1], node.text.strip().split(":")[-1]))
            elif name == "typedMember":
                members.append(("typed", ""))
        contexts[c.get("id")] = (dates, members)
    out = []
    for node in root:
        tag = node.tag.split("}")[-1]
        if tag not in (COVER, *WEIGHTED) or not node.text:
            continue
        dates, members = contexts[node.get("contextRef")]
        if len(members) > 1 or (members and members[0][0] != CLASS_AXIS):
            continue
        out.append({"tag": tag, "val": float(node.text), "start": dates.get("startDate"),
                    "end": dates.get("endDate") or dates.get("instant"),
                    "member": members[0][1] if members else None})
    return out


def _instance(cik, accession, agent):
    base = ARCHIVE.format(cik, accession.replace("-", ""))

    def make():
        content = _download(base + "index.json", agent)
        names = [i["name"] for i in json.loads(content)["directory"]["item"]] if content else []
        xml = [n for n in names if n.endswith("_htm.xml")] or \
            [n for n in names if n.endswith(".xml") and not re.search(r"_(cal|def|lab|pre)\.xml$|^R\d|Summary", n)]
        return parse_instance(_download(base + xml[0], agent)) if xml else []

    return _cached(f"sec/class/{cik:010d}_{accession}.json.gz", base, make)


def pick(facts, rule, report):
    """Số cổ phiếu của một hồ sơ: (giá trị, ngày cuối kỳ) hoặc None."""
    if rule["method"] == "cover":
        rows = [f for f in facts if f["tag"] == COVER]
        rows = [f for f in rows if f["member"]] or rows  # có chia hạng thì không cộng thêm số tổng
        if not rows:
            return None
        day = max(f["end"] for f in rows)
        by_class = {f["member"]: f["val"] for f in rows if f["end"] == day}
        ratio = rule.get("members", {})
        total = sum(v * ratio.get(k or "", 1) for k, v in by_class.items())
        return (total, day) if total > 0 else None
    # members: {hạng: hệ số quy về hạng có giá}, xét theo thứ tự; "" = số không chia hạng.

    def current(tag, member):
        rows = [f for f in facts if f["tag"] == tag and f["start"] and f["val"] > 0
                and (f["member"] or "") == member]
        if not rows:
            return None
        end = max(f["end"] for f in rows)
        if (pd.Timestamp(report) - pd.Timestamp(end)).days > 45:
            return None
        # kỳ hiện tại (muộn nhất), trong đó kỳ ngắn nhất (quý thay vì lũy kế)
        return max((f for f in rows if f["end"] == end), key=lambda f: f["start"])

    for tag in WEIGHTED:
        for member, multiplier in rule["members"].items():
            best = current(tag, member)
            if best is None:
                continue
            return best["val"] * multiplier, best["end"]
    return None


def shares(cik_list, rule, agent, start):
    """DataFrame end, filed, val cho một mã."""
    rows = []
    for cik in cik_list:
        for accession, filed, report in filings(cik, start, agent):
            found = pick(_instance(cik, accession, agent), rule, report)
            if found:
                rows.append((found[1], filed, found[0]))
    df = pd.DataFrame(rows, columns=["end", "filed", "val"])
    for c in ("end", "filed"):
        df[c] = pd.to_datetime(df[c]).astype("datetime64[us]")
    return df
