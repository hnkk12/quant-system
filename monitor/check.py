"""Gom cảnh báo và chỉ số trôi mô hình cho một thị trường."""
import pandas as pd

from data import io
from data.config import load_config

from . import alerts, drift, paper, strategy


FEATURE_NAMES = {"mom_12_1": "đà tăng 12 tháng", "roe": "lãi trên vốn", "fcf_margin": "biên dòng tiền tự do",
                 "ep": "lợi nhuận/giá", "mom_6": "lãi 6 tháng", "vol": "biến động",
                 "ma_ratio": "cách trung bình 200 ngày"}


def portfolio(market, data=None):
    """Danh mục đích mới nhất của chiến lược đang chọn kèm cảnh báo dừng."""
    data = data or strategy.load(market, latest=True)
    built = strategy.build(market, data, latest=True)
    day, weights = strategy.current(built["weights"])
    last = data["prices"]["date"].max()
    found = alerts.stale(market, last) + alerts.drawdown_alert(market, paper.equity_curve(market))
    if strategy.picks_names(market):
        found += alerts.limit_violations(market, weights, data, built["bundle"]["sectors"], day)
    # "weights" là danh mục hiện tại {mã: tỷ trọng}, thay bảng mọi kỳ của built
    return {**built, "market": market, "data": data, "last": last, "signal_date": day, "weights": weights,
            "alerts": found, "stop": any(a.stop for a in found)}


def drift_report(market):
    """IC chỉ tính trước holdout (IC cũng là hiệu suất) trừ khi config cho phép; PSI dùng đặc trưng mới nhất."""
    cfg = load_config("risk")["drift"]
    out, found = {}, []
    if not strategy.picks_names(market):
        return out, found
    latest = strategy.load(market, latest=True)
    bundle = strategy.build(market, latest, latest=True)["bundle"]
    scores, prices = bundle["scores"], latest["prices"]
    if not cfg.get("ic_include_holdout", False):
        cut = io.holdout_start()
        scores, prices = scores[scores["signal_date"] < cut], prices[prices["date"] < cut]
    ic, n, last = drift.recent_ic(scores, prices, cfg["ic_window_months"])
    out["ic"] = {"rank_ic": ic, "periods": n, "last": last}
    if ic < 0:
        number = f"{ic:.3f}".replace(".", ",")
        found.append(alerts.Alert(market, "Điểm dự báo kém", (
            f"trong {n} tháng cuối đo được (điểm tới {pd.Timestamp(last):%m/%Y}), mã điểm cao lại lãi kém hơn một "
            f"chút ở tháng sau (rank IC {number}; 0 là không dự báo được gì). Số đo dừng ở đó vì từ "
            f"{io.holdout_start():%d/%m/%Y} là đoạn để riêng, chỉ dùng một lần để kiểm cuối."), False))
    out["psi"] = drift.feature_psi(bundle["features"], market, io.holdout_start())
    for name, value in out["psi"].items():
        if value > cfg["psi_threshold"]:
            found.append(alerts.Alert(market, "phân bố lệch", (
                f"số liệu \"{FEATURE_NAMES.get(name, name)}\" gần đây khác xa lúc mô hình học (PSI {value:.2f}, ngưỡng "
                f"{cfg['psi_threshold']}), kết quả càng khó tin").replace(".", ",", 2), False))
    return out, found


def run(args=None):
    stop = False
    for market in strategy.MARKETS:
        state = portfolio(market)
        metrics, extra = drift_report(market)
        print(f"== {market}: {strategy.describe(market)}")
        print(f"  dữ liệu tới {state['last']:%d/%m/%Y}; tín hiệu danh mục {state['signal_date']:%d/%m/%Y}")
        if "ic" in metrics:
            print(f"  rank IC {metrics['ic']['periods']} kỳ (trước holdout): {metrics['ic']['rank_ic']:.3f}")
            print("  PSI: " + ", ".join(f"{k}={v:.2f}" for k, v in metrics["psi"].items()))
        equity = paper.equity_curve(market)
        print(f"  paper: {'chưa chạy' if equity is None else f'{len(equity)} ngày, vốn {equity.iloc[-1]:,.2f} USD'}")
        for a in state["alerts"] + extra:
            print(f"  [{'DỪNG' if a.stop else 'chú ý'}] {a.kind}: {a.message}")
        if not state["alerts"] + extra:
            print("  không có cảnh báo")
        stop |= state["stop"]
    return 2 if stop else 0
