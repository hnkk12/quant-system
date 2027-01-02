import argparse
import os
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # trước khi nạp numpy

COMMANDS = {
    "update": "tải/cập nhật dữ liệu và chạy cổng chất lượng",
    "research": "phân tích tín hiệu",
    "backtest": "backtest trên giai đoạn trước holdout",
    "models": "so các phương án mô hình (ML, F0), xuất models.html",
    "v2": "vòng V2: dữ liệu mới, mô hình V1-V6",
    "quant": "họ B-E qua ba cửa thời gian",
    "holdout": "chạy holdout (một lần, sau khi chốt DECISIONS.md)",
    "report": "xuất index.html (tóm tắt) từ kết quả đã lưu",
    "watchlist": "xuất watchlist.html",
    "paper": "giao dịch giả lập",
    "daily": "việc hằng ngày: giá mới, rủi ro, ba sổ giả lập, sổ thành tích, trang hang_ngay.html",
    "monitor": "kiểm trôi mô hình và cảnh báo",
}


def update(args):
    from data.update import run
    return run(args)


def research(args):
    from report.build import run_research
    path, summaries = run_research()
    for market, table in summaries.items():
        print(f"== {market}\n{table.round(3).to_string(index=False)}")
    print(f"Báo cáo: {path}")
    return 0 if summaries else 1


def backtest(args):
    from report.build import run_backtests
    path, results = run_backtests()
    for market, result in results.items():
        table = result["table"]
        if result.get("futures"):
            print("== futures")
            print(result["futures"][0][["variant", "scenario", "cagr", "sharpe", "max_drawdown", "funding_usd",
                                        "liquidations"]].round(3).to_string(index=False))
        columns = ["method", "scenario", "cagr", "volatility", "sharpe", "max_drawdown", "turnover", "final_usd"]
        print(f"== {market} {result['start']:%Y-%m-%d} .. {result['end']:%Y-%m-%d}")
        print(table[columns].round(3).to_string(index=False))
    print(f"Báo cáo: {path}")
    return 0 if results else 1


def models(args):
    from report.models import run_models
    out = run_models()
    for group, g in out["groups"].items():
        print(f"== {group}: chọn {g['chosen']}, Sharpe cao nhất {g['best']}, PBO {g['pbo']:.2f}, "
              f"lần thử {g['n_trials']}")
        print(g["table"].sort_values("sharpe", ascending=False).to_string(float_format=lambda v: f"{v:.3f}"))
        if g["robust"] is not None:
            print(g["robust"].to_string(float_format=lambda v: f"{v:.3f}"))
    print(out["ml"]["choices"].to_string(index=False))
    print(out["ml"]["choices_s7"].to_string(index=False))
    d = out["diag"]
    print(d["ic"].round(3).to_string())
    print(f"{d['name']}: top3 {d['top']}, bỏ 3 mã CAGR {d['without']['cagr']:.3f} Sharpe {d['without']['sharpe']:.2f}, "
          f"thiếu giá {d['share']:.3f}, cận {d['bounds']}")
    print(f"Báo cáo: {out['path']}")
    return 0


def v2(args):
    from report.v2 import run_v2
    try:
        out = run_v2()
    except FileNotFoundError as e:
        print(f"{e}\nCần bảng stocks_v2 (docs/nghien_cuu/HOP_DONG_V2.md).", file=sys.stderr)
        return 1
    columns = ["sharpe", "sharpe_2x", "max_drawdown", "sharpe_truoc2020", "sharpe_tu2020", "ic", "t_ic", "dat"]
    print(out["table"][columns].to_string(float_format=lambda x: f"{x:.3f}"))
    print("D31:", out["d31"])
    print(f"PBO {out['pbo']:.2f}, lần thử {out['n_trials']}\nBáo cáo: {out['path']}")
    return 0


def quant(args):
    from evaluation.stability import GateError
    from report import quant as q
    try:
        if args.names and all(n.startswith("G") for n in args.names):
            from report import factor
            if args.gate == "Q1":
                table = factor.explore()
                print(table[["name", "sharpe", "bench_sharpe", "verdict"]].to_string(index=False))
                print(f"chọn {table.attrs['picked']}")
            else:
                print(factor.gate(args.gate, args.names)[["name", "sharpe", "bench_sharpe", "verdict"]].to_string(index=False))
        elif args.gate == "Q1":
            for family, table in q.explore(tuple(args.names) or q.FAMILIES).items():
                print(f"== {family}: {len(table)} bản, chọn {table.attrs['picked']}")
        else:
            columns = ["name", "sharpe", "bench_sharpe", "max_drawdown", "rolling", "dsr", "m1", "m2", "m3", "m4",
                       "m5", "uncertain", "stable"]
            print(q.gate(args.gate, args.names)[columns].to_string(index=False))
    except GateError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def holdout(args):
    from report.holdout import HoldoutLocked, run_holdout
    try:
        path, table = run_holdout(args.rerun_reason)
    except HoldoutLocked as e:
        print(e, file=sys.stderr)
        return 1
    columns = ["group", "id", "total_return", "cagr", "sharpe", "sharpe_low", "sharpe_high", "max_drawdown"]
    print(table[columns].round(3).to_string(index=False))
    print(f"Báo cáo: {path}")
    return 0


# bảng phải có trước khi chạy lệnh
NEEDS = {"research": ("stocks", "crypto"), "backtest": ("stocks", "crypto"), "models": ("stocks", "crypto"),
         "holdout": ("stocks", "crypto"), "watchlist": ("stocks", "crypto"), "paper": ("stocks", "crypto"),
         "monitor": ("stocks", "crypto")}


def missing_data(command):
    """Một dòng giải thích nếu thiếu dữ liệu, None nếu đủ."""
    if command not in NEEDS:
        return None
    from data import io
    from data.config import data_dir
    from report.pipeline import TABLES
    tables = [t for market in NEEDS[command] for t in TABLES[market]] + ["factors"]
    missing = [t for t in tables if not io.table_path(t).exists()]
    if missing:
        return (f"Thiếu bảng {', '.join(missing)} trong {data_dir()}. Đặt QF_DATA_DIR đúng thư mục dữ liệu "
                "hoặc chạy `run.py update`.")
    return None


def report(args):
    from report import holdout, index, lab_page, methods_page, trials, trung_hoa
    try:
        holdout.rerender()
        trials.build()
        methods_page.build()
        lab_page.build()
        trung_hoa.build()
        path = index.build()
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Báo cáo: {path}")
    return 0


def watchlist(args):
    from report.watchlist import run
    return run()


def paper(args):
    from monitor.paper import run
    return run()


def monitor(args):
    from monitor.check import run
    return run()


def daily(args):
    from systematic.live import run
    return run(update=not args.offline)


HANDLERS = {"daily": daily, "report": report, "watchlist": watchlist, "paper": paper, "monitor": monitor, "holdout": holdout, "update": update, "research": research, "backtest": backtest, "models": models, "v2": v2, "quant": quant}  # tên lệnh -> hàm(args) trả mã thoát
NOT_IMPLEMENTED = 3


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run.py", description="Nghiên cứu và lọc mã stocks Mỹ + crypto")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--debug", action="store_true", help="in đầy đủ traceback khi lỗi")
        if name == "daily":
            p.add_argument("--offline", action="store_true", help="không tải gì, chỉ tính lại từ dữ liệu đang có")
        if name == "quant":
            p.add_argument("gate", choices=["Q1", "Q2", "Q3"])
            p.add_argument("names", nargs="*", help="Q1: họ (B C D E); Q2, Q3: tên bản đã khóa")
        if name == "holdout":
            p.add_argument("--rerun-reason", help="bắt buộc khi chạy lại; được ghi vào sổ")
    args = parser.parse_args(argv)
    handler = HANDLERS.get(args.command)
    if handler is None:
        print(f"Lệnh '{args.command}' chưa làm.", file=sys.stderr)
        return NOT_IMPLEMENTED
    try:
        problem = missing_data(args.command)
        if problem:
            print(problem, file=sys.stderr)
            return 1
        return handler(args)
    except Exception as e:
        if args.debug:
            raise
        message = " ".join(str(e).split())[:400]
        advice = "" if "run.py update" in message else f"\n{hint(e)}"
        print(f"Lỗi ({type(e).__name__}): {message}{advice}", file=sys.stderr)
        return 1


def hint(error):
    """Cách sửa cho các lỗi hay gặp."""
    name = type(error).__name__
    if isinstance(error, FileNotFoundError):
        return "Thiếu file: kiểm QF_DATA_DIR hoặc chạy `run.py update`."
    if "Arrow" in name or "parquet" in str(error).lower():
        return "File dữ liệu hỏng: xóa file được nêu rồi chạy `run.py update`."
    if name in ("ScannerError", "ParserError") or isinstance(error, KeyError):
        return "Kiểm lại các file trong config/ (so với bản trong git)."
    if isinstance(error, MemoryError):
        return "Hết RAM: đóng bớt chương trình hoặc đặt QF_WORKERS=1."
    return "Thêm --debug để xem chi tiết."


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main())
