"""Họ G (CHUONG_TRINH_QUY.md, "Vòng 2"): rổ cổ phiếu lớn theo nhân tố từ thư viện Kenneth French, không canh thời điểm.

Tải bằng `python -m alpha.factor`; ghi vào data/raw/french_portfolios/. Bảng biến động chỉ có theo tháng nên
G2, G6 (cần rổ biến động thấp theo ngày) không dựng được.
"""
import io as _io
import zipfile

import numpy as np
import pandas as pd

from data import fetch

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FOLDER = "french_portfolios"
# rổ -> (file, cột "Big" có đặc tính tốt)
BASKETS = {"value": ("6_Portfolios_2x3_daily_CSV.zip", "BIG HiBM"),
           "profit": ("6_Portfolios_ME_OP_2x3_daily_CSV.zip", "BIG HiOP"),
           "invest": ("6_Portfolios_ME_INV_2x3_daily_CSV.zip", "BIG LoINV"),
           "momentum": ("6_Portfolios_ME_Prior_12_2_Daily_CSV.zip", "BIG HiPRIOR")}
TURNOVER = {"value": 1.0, "profit": 1.0, "invest": 1.0, "momentum": 3.0}  # vòng quay bên trong rổ, lần/năm
TRADE_BPS = 10
FUND_FEE = 0.0015
SPY_FROM = pd.Timestamp("1993-01-29")  # trước đó mốc cổ phiếu là thị trường CRSP của French


def parse(text, column):
    """Khối đầu tiên (tỷ trọng vốn hóa) của một file danh mục ngày; trả lợi suất dạng thập phân."""
    lines = text.splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith(",") and column in [c.strip() for c in l.split(",")])
    index = [c.strip() for c in lines[head].split(",")].index(column)
    dates, values = [], []
    for line in lines[head + 1:]:
        parts = line.split(",")
        if not (len(parts[0].strip()) == 8 and parts[0].strip().isdigit()):
            break
        dates.append(parts[0].strip())
        values.append(float(parts[index]))
    out = pd.Series(values, index=pd.to_datetime(dates, format="%Y%m%d"))
    return out.where(out > -99) / 100


def download():
    for file, _ in BASKETS.values():
        fetch.fetch(f"{FOLDER}/{file}", FRENCH + file)


def load(end):
    """Lợi suất ngày của bốn rổ tới ngày `end`."""
    out = {}
    for name, (file, column) in BASKETS.items():
        with zipfile.ZipFile(_io.BytesIO((fetch.raw_dir() / FOLDER / file).read_bytes())) as z:
            out[name] = parse(z.read(z.namelist()[0]).decode("latin-1"), column)
    table = pd.DataFrame(out).sort_index()
    return table[table.index <= pd.Timestamp(end)]


def drag(name, mult=1.0):
    """Phí mỗi phiên của rổ: mua + bán theo vòng quay giả định, cộng phí quỹ."""
    if name == "bond":
        return 0.0
    internal = TURNOVER.get(name, 0.0) * 2 * TRADE_BPS / 1e4
    return mult * (internal + FUND_FEE) / 252


def index_prices(returns, mult=1.0):
    """Đường giá của từng tài sản sau phí nội bộ; thiếu lợi suất (trước khi có dữ liệu) thì NaN."""
    out = {}
    for name, r in returns.items():
        r = r.dropna()
        out[name] = (1 + r - drag(name, mult)).cumprod()
    return pd.DataFrame(out).reindex(returns.index)


def variants():
    """4 bản đã đăng ký (G2, G6 không dựng được)."""
    return {"G1": {"code": "G1", "months": 3}, "G3": {"code": "G3", "months": 3, "market": 0.5},
            "G4": {"code": "G4", "months": 3, "window": 252}, "G5": {"code": "G5", "months": 3, "stock": 0.6}}


def neighbors(params):
    """Bản lân cận cho mục 3: đổi tần suất cân, và tham số riêng của bản (chốt trước khi chạy)."""
    out = [{**params, "months": m} for m in (1, 6)]
    for key, values in (("market", (0.4, 0.6)), ("window", (126, 504)), ("stock", (0.5, 0.7))):
        if key in params:
            out += [{**params, key: v} for v in values]
    return out


def signal_days(days, months):
    """Phiên cuối mỗi `months` tháng theo lịch (quý: 3, 6, 9, 12)."""
    s = pd.Series(days, index=days)
    last = s.groupby(days.to_period("M")).max()
    return pd.DatetimeIndex(last[last.index.month % months == 0])


def weights(returns, params, days, drop=None):
    """Tỷ trọng tại mỗi ngày cân; chỉ dùng lợi suất tới ngày đó."""
    baskets = [b for b in BASKETS if b != drop]
    base = pd.Series(1 / len(baskets), index=baskets)
    rows = {}
    for date in days:
        w = base
        if params["code"] == "G4":
            past = returns[baskets].loc[:date].iloc[-params["window"]:]
            if len(past.dropna()) < params["window"]:
                continue
            w = 1 / past.std()
            w /= w.sum()
        if params["code"] == "G3":
            share = 0.0 if drop == "market" else params["market"]
            w = pd.concat([base * (1 - share), pd.Series({"market": share})])
        if params["code"] == "G5":
            w = pd.concat([base * params["stock"], pd.Series({"bond": 1 - params["stock"]})])
        rows[date] = w
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=returns.columns).fillna(0.0)


def drop_names(params):
    return [*BASKETS, *(["market"] if params["code"] == "G3" else [])]


def bench_returns(market, spy):
    """Mốc cổ phiếu: S&P 500 tổng lợi suất (SPY) từ khi có ETF, trước đó thị trường CRSP."""
    r = market.copy()
    etf = spy.sort_index().pct_change().dropna()
    etf = etf[etf.index > SPY_FROM]
    r.loc[r.index.isin(etf.index)] = etf.reindex(r.index[r.index.isin(etf.index)])
    return r


if __name__ == "__main__":
    download()
    print({k: (str(v.first_valid_index())[:10], str(v.last_valid_index())[:10])
           for k, v in load("2024-12-23").items()}, np.round(load("2024-12-23").mean() * 252, 3).to_dict())
