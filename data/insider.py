"""SEC Insider Transactions Data Sets (Form 3/4/5, ZIP theo quý) -> giao dịch thị trường mở mã P, S.

`python -m data.insider` tải ZIP vào raw/sec_insider và ghi processed/stocks_v2/insider_trades.parquet.
"""
import io as _io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import fetch
from .config import data_dir, load_config
from .fundamentals import user_agent

BASE = "https://www.sec.gov/files/{}/data/insider-transactions-data-sets/{}_form345.zip"
FIRST, LAST = "2006q1", "2026q3"  # trang SEC liệt kê tới đây


def quarters(first=FIRST, last=LAST):
    return [str(p).lower() for p in pd.period_range(first.upper(), last.upper(), freq="Q")]


def v2_dir():
    return data_dir() / "processed" / "stocks_v2"


def download():
    agent = user_agent()
    rate = load_config("data")["sec"]["max_requests_per_second"]

    def one(q):
        folders = ["structureddata", "datastandardsinnovation"]
        if q >= "2026q2":
            folders.reverse()
        for folder in folders:
            path = fetch.fetch(f"sec_insider/{q}_form345.zip", BASE.format(folder, q), per_second=rate,
                               user_agent=agent)
            if path:
                return path
        raise RuntimeError(f"Không có ZIP insider {q}")

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, quarters()))


def _tsv(z, name, cols):
    with z.open(name) as f:
        return pd.read_csv(f, sep="\t", usecols=lambda c: c in cols, dtype=str, quoting=3, encoding="latin-1")


def parse_zip(content, ciks):
    """Giao dịch không phái sinh mã P/S của các công ty trong `ciks`, mỗi dòng một giao dịch."""
    with zipfile.ZipFile(_io.BytesIO(content)) as z:
        sub = _tsv(z, "SUBMISSION.tsv", {"ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"})
        sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
        sub = sub.assign(cik=pd.to_numeric(sub["ISSUERCIK"], errors="coerce"))
        sub = sub[sub["cik"].isin(ciks)]
        own = _tsv(z, "REPORTINGOWNER.tsv", {"ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP",
                                             "RPTOWNER_TITLE"})
        trans = _tsv(z, "NONDERIV_TRANS.tsv", {"ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                               "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"})
    trans = trans[trans["TRANS_CODE"].isin(["P", "S"]) & trans["ACCESSION_NUMBER"].isin(sub["ACCESSION_NUMBER"])]
    own = own[own["ACCESSION_NUMBER"].isin(sub["ACCESSION_NUMBER"])].fillna("")
    # hồ sơ nhiều người cùng khai (quỹ và người quản lý): tính là một người, chức danh gộp lại
    own = own.groupby("ACCESSION_NUMBER", as_index=False).agg(
        owner=("RPTOWNERCIK", "min"), relationship=("RPTOWNER_RELATIONSHIP", " ".join),
        title=("RPTOWNER_TITLE", " ".join))
    df = trans.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    day = lambda s: pd.to_datetime(s, format="%d-%b-%Y", errors="coerce").astype("datetime64[us]")
    return pd.DataFrame({
        "accession": df["ACCESSION_NUMBER"], "form": df["DOCUMENT_TYPE"], "cik": df["cik"].astype("int64"),
        "owner": pd.to_numeric(df["owner"], errors="coerce"), "relationship": df["relationship"], "title": df["title"],
        "filed": day(df["FILING_DATE"]), "trans_date": day(df["TRANS_DATE"]), "code": df["TRANS_CODE"],
        "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
    })


OFFICER = r"\b(?:CEO|CFO|COO)\b|CHIEF (?:EXECUTIVE|FINANCIAL|OPERATING)|(?<!VICE )(?<!VICE-)PRESIDENT|CHAIR"


def senior(relationship, title):
    """Lãnh đạo cấp cao: CEO, CFO, COO, President (không tính Vice President), Chairman."""
    title = title.str.upper().str.replace(r"(?:EXECUTIVE|SENIOR|SR\.?|EXEC\.?) VICE", "VICE", regex=True)
    return relationship.str.contains("Officer|Director") & title.str.contains(OFFICER, regex=True)


def build(ciks):
    frames = [parse_zip(p.read_bytes(), ciks) for p in download()]
    df = pd.concat(frames, ignore_index=True).dropna(subset=["filed", "shares"])
    # bản sửa 4/A lặp lại giao dịch đã khai: giữ bản nộp đầu tiên
    df = df.sort_values(["filed", "accession"], kind="stable")
    key = ["cik", "owner", "trans_date", "code", "shares", "price"]
    first = df.groupby(key, dropna=False)["accession"].transform("first")
    df = df[df["accession"] == first].reset_index(drop=True)
    path = v2_dir() / "insider_trades.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def all_ciks():
    """CIK của mọi mã trong bảng issuers cũ và bản V2 (nếu đã có)."""
    out = set()
    for path in [data_dir() / "processed" / "stocks" / "issuers.parquet", v2_dir() / "issuers.parquet"]:
        if path.exists():
            out |= set(pd.read_parquet(path)["cik"].astype(int))
    return out


if __name__ == "__main__":
    d = build(all_ciks())
    print(len(d), d["cik"].nunique(), d["filed"].min(), d["filed"].max())


def ticker_map():
    """symbol (như khai trên Form 3/4/5), cik, quarter, n. Dùng để tìm CIK của mã đã hủy niêm yết."""
    out = []
    for q in quarters():
        with zipfile.ZipFile(fetch.raw_dir() / f"sec_insider/{q}_form345.zip") as z:
            s = _tsv(z, "SUBMISSION.tsv", {"ISSUERCIK", "ISSUERTRADINGSYMBOL"})
        s = s.assign(symbol=s["ISSUERTRADINGSYMBOL"].str.upper().str.strip().str.replace(r"[./]", "-", regex=True),
                     cik=pd.to_numeric(s["ISSUERCIK"], errors="coerce")).dropna(subset=["symbol", "cik"])
        out.append(s.groupby(["symbol", "cik"]).size().rename("n").reset_index().assign(quarter=q))
    return pd.concat(out, ignore_index=True).astype({"cik": "int64"})
