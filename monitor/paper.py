"""Giao dịch giả lập: ghi tín hiệu từ ngày bắt đầu, khớp bằng engine backtest. Không nối với sàn nào.

<QF_DATA_DIR>/processed/paper/<thị trường>/: signals.csv (chỉ thêm), orders, trades, positions, equity.
Chạy lại cùng ngày cho cùng kết quả, không ghi trùng.
"""
import pandas as pd

from data.config import data_dir, load_config
from engine.backtest import run_backtest
from engine.types import CASH
from report import pipeline

from . import strategy

SIGNAL_COLUMNS = ["signal_date", "symbol", "weight", "source_date", "model"]
ENGINE = {"stocks": "stocks", "crypto": "crypto_spot"}
ORDER_COLUMNS = ["decided", "symbol", "side", "target_weight", "current_weight", "est_usd", "ref_price"]


def folder(market):
    return data_dir() / "processed" / "paper" / market


def read_signals(market):
    path = folder(market) / "signals.csv"
    if not path.exists():
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    return pd.read_csv(path, parse_dates=["signal_date", "source_date"])


def equity_curve(market):
    path = folder(market) / "equity.csv"
    if not path.exists():
        return None
    equity = pd.read_csv(path, parse_dates=["date"]).set_index("date")["equity"]
    return equity if len(equity) else None


def add_signal(signals, weights, source_date, today, model):
    """Thêm danh mục đích mới, đề ngày dữ liệu hiện có (khớp ở phiên sau, không lùi ngày).

    Đổi chiến lược trong cùng ngày dữ liệu thì thay tín hiệu của ngày đó, vì nó chưa khớp.
    """
    if len(signals):
        last = signals[signals["signal_date"] == signals["signal_date"].max()]
        same = last["source_date"].iloc[0] == source_date and last["model"].iloc[0] == model
        if same or today < last["signal_date"].iloc[0]:
            return signals
        signals = signals[signals["signal_date"] < today]
    rows = [(today, s, w, source_date, model) for s, w in sorted(weights.items())] or \
        [(today, CASH, 0.0, source_date, model)]
    new = pd.DataFrame(rows, columns=SIGNAL_COLUMNS)
    return new if signals.empty else pd.concat([signals, new], ignore_index=True)


def simulate(market, signals, prices, costs):
    start = signals["signal_date"].min()
    window = prices[prices["date"] >= start - pd.Timedelta(days=150)]
    weights = signals[["signal_date", "symbol", "weight"]]
    return run_backtest(weights, window, costs, costs["initial_capital_usd"], market=ENGINE[market],
                        cash_rate=pipeline.cash_rate(market, window["date"]))


def pending_orders(signals, result, prices, last):
    """Lệnh của tín hiệu đề ngày dữ liệu cuối (chưa có phiên để khớp)."""
    day = signals["signal_date"].max()
    if day < last:
        return pd.DataFrame(columns=ORDER_COLUMNS)
    target = signals[(signals["signal_date"] == day) & (signals["symbol"] != CASH)].set_index("symbol")["weight"]
    pos = result.positions[result.positions["date"] == last].set_index("symbol")["weight"] \
        if len(result.positions) else pd.Series(dtype=float)
    equity = float(result.equity["equity"].iloc[-1])
    close = prices[prices["date"] == last].set_index("symbol")["close"]
    rows = []
    for s in sorted(set(target.index) | set(pos.index)):
        want, have = float(target.get(s, 0.0)), float(pos.get(s, 0.0))
        if abs(want - have) * equity >= 0.01:
            rows.append((day, s, "buy" if want > have else "sell", want, have, abs(want - have) * equity,
                         close.get(s)))
    return pd.DataFrame(rows, columns=ORDER_COLUMNS)


def run_market(market, state):
    """state: kết quả monitor.check.portfolio. Có cảnh báo dừng thì chỉ định giá, không thêm danh mục mới."""
    out = folder(market)
    signals = read_signals(market)
    prices = state["prices"]
    last = prices["date"].max()
    if len(signals) and signals["signal_date"].max() > last:
        return {"behind": (last, signals["signal_date"].max())}  # dữ liệu lùi: không ghi đè sổ
    if not state["stop"]:
        signals = add_signal(signals, state["weights"], state["signal_date"], last, strategy.model_key(market))
    if signals.empty:
        return None
    out.mkdir(parents=True, exist_ok=True)
    signals.to_csv(out / "signals.csv", index=False, date_format="%Y-%m-%d")
    costs = load_config("costs")
    result = simulate(market, signals, prices, costs)
    start = signals["signal_date"].min()
    equity = result.equity[result.equity["date"] >= start].copy()
    equity["pnl"] = equity["equity"] - costs["initial_capital_usd"]
    orders = pending_orders(signals, result, prices, last)
    if state["stop"]:
        orders = orders.iloc[0:0]
    for name, df in [("equity", equity), ("trades", result.trades), ("positions", result.positions),
                     ("orders", orders)]:
        df.to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    return {"equity": equity, "orders": orders, "trades": result.trades}


def run(args=None):
    from .check import portfolio

    stopped = behind = False
    for market in strategy.MARKETS:
        state = portfolio(market)
        done = run_market(market, state)
        print(f"== {market}: {strategy.describe(market)}")
        if state["stop"]:
            stopped = True
            print("  KHÔNG xuất danh mục mới vì: " + "; ".join(a.message for a in state["alerts"] if a.stop))
        if done is None:
            print("  chưa có vị thế giả lập")
            continue
        if "behind" in done:
            last, signal = done["behind"]
            print(f"  KHÔNG ghi gì: dữ liệu tới {last:%d/%m/%Y} cũ hơn sổ giả lập (tín hiệu {signal:%d/%m/%Y}). "
                  f"Chạy `run.py update` hoặc kiểm QF_DATA_DIR. Sổ: {folder(market)}")
            behind = True
            continue
        print(f"  vốn {done['equity']['equity'].iloc[-1]:,.2f} USD, lãi lỗ {done['equity']['pnl'].iloc[-1]:+,.2f}; "
              f"{len(done['orders'])} lệnh định đặt, {len(done['trades'])} lệnh đã khớp. File: {folder(market)}")
    return 2 if stopped else 1 if behind else 0
