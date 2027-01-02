"""`run.py update`: tải (file đã có thì không tải lại), dựng bảng processed, chạy cổng chất lượng, ghi data_quality.md."""
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor

from . import crypto, download, fundamentals, io, quality, report, universe
from .config import ROOT, data_dir, is_real_data_dir


def _write_guarded(df, table, reviewed):
    """Không ghi đè khi bảng mới mất mã so với lần trước: giữ bảng cũ. Trả danh sách mã mất."""
    lost = []
    if io.table_path(table).exists():
        lost = quality.lost_symbols(io.read_table(table, include_holdout=True), df, table, reviewed)
    if lost:
        print(f"CỔNG: {table} mất {len(lost)} mã so với lần trước, GIỮ BẢNG CŨ: {', '.join(lost[:20])}. "
              "Nếu mất là đúng, thêm dòng gate `lost` vào data/reviewed.csv", flush=True)
    else:
        io.write_table(df, table)
    return lost


def _fundamentals(ciks, splits, symbols, reviewed):
    table, missing = fundamentals.build(ciks, splits, symbols)
    io.write_table(fundamentals.issuer_table(ciks, symbols), "issuers")
    io.write_table(quality.apply_reviewed(table, "fundamentals", reviewed), "fundamentals")
    return missing


def _stocks(reviewed):
    membership, _, ciks, checks = universe.sp500()
    prices, splits, missing = download.build_stocks(membership)
    prices = quality.apply_reviewed(prices, "stocks_prices", reviewed)
    io.write_table(membership, "membership")
    lost = _write_guarded(prices, "stocks_prices", reviewed)
    io.write_table(splits, "splits")
    io.write_table(download.build_factors(), "factors")
    print(f"stocks: {prices['symbol'].nunique()} mã có giá, {len(missing)} mã không lấy được", flush=True)
    info = {"missing": missing, "checks": checks, "lost_stocks_prices": lost}
    try:
        info["no_fundamentals"] = _fundamentals(ciks, splits, sorted(prices["symbol"].unique()), reviewed)
    except BrokenExecutor:
        raise
    except RuntimeError as e:  # thiếu SEC_CONTACT_EMAIL hoặc bị SEC chặn
        info["sec_error"] = str(e)
        print(f"SEC: {e}", flush=True)
    return info


def _crypto(reviewed):
    spot, _ = crypto.build_spot()
    spot = quality.apply_reviewed(spot, "crypto_spot", reviewed)
    lost_spot = _write_guarded(spot, "crypto_spot", reviewed)
    futures, funding, scaled = crypto.build_futures(sorted(spot["symbol"].unique()))
    lost_futures = _write_guarded(quality.apply_reviewed(futures, "crypto_futures", reviewed), "crypto_futures",
                                  reviewed)
    io.write_table(funding, "funding")
    return {"scaled": scaled, "lost_crypto_spot": lost_spot, "lost_crypto_futures": lost_futures}


def _stock_perps():
    """Bảng stock_perps, stock_perps_funding; ánh xạ mã ở processed/crypto/stock_perps.csv."""
    stocks = io.load_prices("stocks", include_holdout=True)
    coins = io.load_prices("crypto_spot", include_holdout=True)["symbol"].unique()
    prices, rates, mapping = crypto.build_stock_perps(stocks, io.load_splits(), coins)
    if prices is not None:
        io.write_table(prices.sort_values(["date", "symbol"]).reset_index(drop=True), "stock_perps")
        io.write_table(rates.sort_values(["time", "symbol"]).reset_index(drop=True), "stock_perps_funding")
    mapping.to_csv(io.table_path("stock_perps").with_suffix(".csv"), index=False)
    return mapping


def run(args=None):
    reviewed = quality.load_reviewed()
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(_stocks, reviewed), pool.submit(_crypto, reviewed)]
        try:
            info = {k: v for job in jobs for k, v in job.result().items()}
        except RuntimeError as e:
            print(f"UPDATE DỪNG: {e}", flush=True)
            return 1
    info["stock_perps"] = _stock_perps()
    return check(info, reviewed)


def write_report(text):
    """data_quality.md đi theo thư mục dữ liệu; chỉ chép vào repo khi đó là dữ liệu thật."""
    targets = [data_dir() / "data_quality.md"]
    if is_real_data_dir():
        targets.append(ROOT / "data_quality.md")
    for path in targets:
        path.write_text(text, encoding="utf-8", newline="\n")


def check(info, reviewed):
    tables = {n: io.read_table(n, include_holdout=True) for n in io.TABLES if io.table_path(n).exists()}
    left, coverage, minor = quality.run(tables, reviewed)
    text = report.render(tables, left, coverage, info, reviewed, minor)
    write_report(text)
    if len(minor):
        print(f"Cảnh báo: {len(minor)} mã-quý chưa có số cổ phiếu mới, đều quá nhỏ để vào danh mục: "
              f"{', '.join(sorted(minor['symbol'].unique()))}", flush=True)
    absent = sorted(set(io.TABLES) - set(tables))
    lost = [k[len("lost_"):] for k, v in info.items() if k.startswith("lost_") and v]
    if len(left) or absent or lost or "sec_error" in info:
        print(f"CỔNG KHÔNG ĐẠT: {len(left)} lỗi, thiếu bảng {absent}, mất mã ở {lost}. Xem data_quality.md", flush=True)
        if len(left):
            print(left.head(20).to_string(index=False))
        return 1
    print("Mọi cổng chất lượng đạt.", flush=True)
    return 0
