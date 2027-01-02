"""Nội dung data_quality.md, sinh từ bảng processed."""
import pandas as pd

from .config import load_config


def _table(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, *rows])


def stock_coverage(membership, prices, benchmark, start):
    """Theo năm: % (mã, phiên) thành viên có giá."""
    days = benchmark["date"][benchmark["date"] >= pd.Timestamp(start)]
    have = pd.MultiIndex.from_frame(prices[["symbol", "date"]])
    rows = []
    for year, d in days.groupby(days.dt.year):
        parts = []
        for r in membership.itertuples():
            m = d[(d >= r.start_date) & (d < r.end_date if pd.notna(r.end_date) else True)]
            parts.append(pd.DataFrame({"symbol": r.symbol, "date": m}))
        member = pd.concat(parts, ignore_index=True)
        ok = pd.MultiIndex.from_frame(member[["symbol", "date"]]).isin(have)
        lost = member["symbol"][~ok].nunique()
        rows.append((year, member["symbol"].nunique(), lost, f"{ok.mean():.1%}"))
    return pd.DataFrame(rows, columns=["năm", "mã thành viên", "mã thiếu giá (ít nhất 1 phiên)", "phủ mã-phiên"])


def render(tables, left, coverage, info, reviewed, minor=()):
    cfg = load_config("data")
    out = ["# Chất lượng dữ liệu", "",
           f"Sinh bởi `run.py update`. Số liệu gồm cả đoạn holdout (chỉ kiểm dữ liệu, "
           "không tính hiệu suất).", "", "## Kết quả cổng"]
    gates = ["trùng khóa", "giá âm/0/thiếu", "nhảy giá", "ngày hổng", "độ phủ tài chính", "vốn hóa", "số cổ phiếu nhảy", "thiếu vốn hóa"]
    count = left.groupby("gate").size() if len(left) else {}
    out.append(_table(pd.DataFrame([(g, "ĐẠT" if not count.get(g, 0) else f"KHÔNG ĐẠT ({count[g]})")
                                    for g in gates], columns=["cổng", "kết quả"])))
    for key, value in info.items():
        if key.startswith("lost_") and value:
            out += ["", f"**KHÔNG ĐẠT:** bảng {key[5:]} mất mã so với lần trước nên giữ bảng cũ: {', '.join(value)}"]
    if len(left):
        out += ["", "Lỗi còn lại (tối đa 50):", "", _table(left.head(50))]
    if len(minor):
        out += ["", "**Cảnh báo, không chặn:** chưa có số cổ phiếu mới, vốn hóa theo số cũ quá nhỏ để vào danh mục: "
                + ", ".join(f"{s} ({', '.join(f'{d:%d/%m/%Y}' for d in g['date'])})" for s, g in minor.groupby("symbol"))]
    if "sec_error" in info:
        out += ["", f"**SEC chưa tải:** {info['sec_error']}"]

    out += ["", "## Bảng dữ liệu"]
    rows = []
    for name, df in tables.items():
        col = "date" if "date" in df else "filed" if "filed" in df else None
        span = f"{df[col].min():%Y-%m-%d} → {df[col].max():%Y-%m-%d}" if col else ""
        rows.append((name, len(df), df["symbol"].nunique() if "symbol" in df else "", span))
    out.append(_table(pd.DataFrame(rows, columns=["bảng", "dòng", "mã", "khoảng"])))

    if "stocks_prices" in tables:
        out += ["", "## Độ phủ giá stocks theo năm", "",
                _table(stock_coverage(tables["membership"], tables["stocks_prices"], tables["stocks_benchmark"],
                                      cfg["start"]["stocks"]))]
    missing = info.get("missing", {})
    out += ["", "## Mã không lấy được giá (thiên lệch sống sót)", "",
            f"{len(missing)} mã từng là thành viên từ {cfg['start']['stocks']} không có giá dùng được. Phần lớn đã bị "
            "mua lại, phá sản hoặc hủy niêm yết. Ảnh hưởng: vũ trụ backtest thiếu chúng, nhiều nhất ở các năm đầu "
            "(xem bảng trên). Mã phá sản (ví dụ FRC, SIVB, SBNY) vắng mặt làm kết quả đẹp hơn thực tế; mã bị mua lại "
            "với giá cao vắng mặt làm ngược lại. Không ước lượng được cỡ sai lệch ròng bằng dữ liệu miễn phí, nên "
            "so sánh với mốc phải đọc theo hướng lạc quan.", ""]
    for reason in sorted(set(missing.values())):
        names = sorted(s for s, r in missing.items() if r == reason)
        out.append(f"- **{reason}** ({len(names)}): {', '.join(names)}")

    if coverage is not None:
        c = coverage.groupby(coverage["date"].dt.year).min().drop(columns="date")
        for col in c.columns[2:]:
            c[col] = c[col].map("{:.0%}".format)
        out += ["", "## Độ phủ tài chính (thấp nhất trong năm, trên thành viên có giá)", "",
                f"Cổng ≥ {cfg['quality']['min_fundamental_coverage']:.0%} áp cho net_income, equity, "
                "shares_outstanding, revenue, cfo, capex. gross_profit và operating_income chỉ báo cáo: nhiều ngành "
                "(ngân hàng, bảo hiểm) không công bố hai mục này.", "",
                _table(c.reset_index().rename(columns={"date": "năm"}))]
    if info.get("no_fundamentals"):
        out += ["", f"Mã có giá nhưng không có số liệu SEC: {', '.join(info['no_fundamentals'])}"]

    if info.get("checks"):
        rows = [(d.strftime("%Y-%m-%d"), a, b, " ".join(x) or "-", " ".join(y) or "-")
                for d, a, b, x, y in info["checks"]]
        out += ["", "## Đối chiếu thành viên S&P 500 với Wikipedia", "",
                "Nguồn chính: github.com/fja05680/sp500. Đối chiếu: bản sửa Wikipedia tại từng ngày (không hoàn toàn "
                "độc lập vì nguồn chính cũng dùng Wikipedia; lệch thường do Wikipedia cập nhật sớm/muộn).", "",
                _table(pd.DataFrame(rows, columns=["ngày", "nguồn chính", "Wikipedia", "chỉ nguồn chính",
                                                   "chỉ Wikipedia"]))]

    out += ["", "## Nhảy giá và ngày hổng đã kiểm (`data/reviewed.csv`)", ""]
    if len(reviewed):
        out.append(_table(reviewed.groupby(["table", "gate", "verdict"]).size().rename("số").reset_index()))

    if "crypto_spot" in tables:
        spot, fut = tables["crypto_spot"], tables.get("crypto_futures")
        a = spot.groupby(spot["date"].dt.year)["symbol"].nunique()
        b = fut.groupby(fut["date"].dt.year)["symbol"].nunique() if fut is not None else {}
        out += ["", "## Crypto theo năm", "",
                _table(pd.DataFrame([(y, n, b.get(y, 0)) for y, n in a.items()],
                                    columns=["năm", "cặp spot (từng vào top)", "mã futures"]))]

    perps = info.get("stock_perps")
    if perps is not None and len(perps):
        out += ["", "## Stock perpetual", "",
                f"{len(perps)} hợp đồng cổ phiếu Mỹ có giá trong bảng stocks, nằm riêng ở bảng `stock_perps`, `stock_perps_funding` "
                "(ánh xạ: `data/processed/crypto/stock_perps.csv`), không lọt vào vũ trụ crypto. Ngày đầu sớm nhất "
                f"{perps['first_date'].min():%Y-%m-%d}: toàn bộ lịch sử nằm trong đoạn holdout. Giao dịch cả cuối tuần "
                "nên chỉ so giá vào ngày sàn chứng khoán mở cửa."]
    out += ["", "## Giả định và giới hạn",
            "- Giá stocks từ Yahoo: không kiểm được bằng nguồn giá thứ hai.",
            "- Mã đổi tên được nối về mã hiện tại (danh sách đổi mã của nguồn chính và `ticker_overrides` trong "
            "config). Ngành GICS là phân loại gần nhất, nên có nhìn trước nhẹ với các đợt đổi phân loại (2018, 2023).",
            "- Spin-off được Yahoo ghi như split: giá trước ngày đó đã chia tỷ số; hai trường hợp Yahoo tính hai lần "
            "(DHR 2016, XRX 2017) đã sửa adj_close.",
            "- SEC: bản công bố đầu tiên; quý suy từ số lũy kế lấy ngày nộp muộn nhất trong các số dùng để tính.",
            "- Crypto: bỏ stablecoin, token đòn bẩy, cổ phiếu token hóa (danh sách trong config). Đổi mệnh giá và "
            "LUNA 2.0 xử lý theo config. Khối lượng âm trong file zip cũ (tràn số) lấy lại qua REST.",
            "- Vũ trụ crypto tính trên mọi cặp USDT có file trên data.binance.vision, gồm cả cặp đã ngừng; cặp bị "
            "gỡ khỏi kho công khai (nếu có) thì không thấy được."]
    if info.get("scaled"):
        out.append("- Futures dùng hợp đồng 1000X, đã quy về 1 coin: " +
                   ", ".join(f"{s} ({n})" for s, n in sorted(info["scaled"].items())) + ".")
    return "\n".join(out) + "\n"
