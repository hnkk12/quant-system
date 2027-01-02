"""`run.py holdout`: chạy đúng một lần danh sách kiểm trong strategy.yaml (mục `holdout`) trên 24 tháng để riêng.

Đây là chỗ DUY NHẤT tính hiệu suất trên đoạn sau mốc. Sổ các lần chạy nằm ở <QF_DATA_DIR>/processed/holdout/.
"""
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from alpha import ml, plans
from data import io
from data.config import ROOT, data_dir, load_config
from engine.backtest import run_backtest
from evaluation.metrics import daily_rf, performance
from evaluation.statistics import bootstrap_sharpe

from . import models, pipeline
from .build import html_table, page

WARMUP_YEARS = 2  # vị thế được nạp bằng cách chạy chiến lược từ trước mốc chừng này năm
PERIODS = {"stocks": 252, "crypto": 365, "mixed": 252}
BLOCK = {"stocks": 21, "crypto": 30, "mixed": 21}


class HoldoutLocked(RuntimeError):
    pass


def ledger_path():
    return data_dir() / "processed" / "holdout" / "runs.csv"


def read_ledger():
    path = ledger_path()
    return pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame()


def write_ledger(table):
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def git_state():
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def locked_settings():
    """Mọi thứ quyết định kết quả: danh sách kiểm và tham số. Hash ghi vào sổ."""
    strategy = load_config("strategy")
    keys = ("holdout", "stocks", "crypto", "preprocess", "portfolio", "ml")
    used = {**{k: strategy[k] for k in keys}, "risk": load_config("risk"), "costs": load_config("costs"),
            "universe": load_config("data")["universe"]}
    text = json.dumps(used, sort_keys=True, default=str)
    return strategy["holdout"], strategy["ml"], hashlib.sha1(text.encode()).hexdigest()[:12]


def load_latest(markets):
    kw = {"include_holdout": True}
    out = {"factors": io.load_factors(**kw)}
    if "stocks" in markets:
        out["stocks"] = {"prices": io.load_prices("stocks", **kw), "benchmark": io.load_benchmark("stocks", **kw),
                         "fundamentals": io.load_fundamentals(**kw), "membership": io.load_membership(),
                         "splits": io.load_splits()}
    if "crypto" in markets:
        out["crypto"] = {"prices": io.load_prices("crypto_spot", **kw),
                         "benchmark": io.load_benchmark("crypto", **kw)}
    return out


class _Builder:
    """Bảng weights của từng dòng trong danh sách kiểm, trên toàn bộ lịch sử tới dữ liệu mới nhất."""

    def __init__(self, data, ml_cfg):
        self.data, self.ml_cfg, self._bundles = data, ml_cfg, {}

    def bundle(self, market):
        if market not in self._bundles:
            self._bundles[market] = pipeline.build_features(market, self.data[market])
        return self._bundles[market]

    def ml_scores(self, plan):
        """Học cuốn chiếu theo năm như giai đoạn trước, gồm cả purge; năm nào chỉ học dữ liệu trước năm đó."""
        data, features = self.data["stocks"], self.bundle("stocks")["features"]
        held = data["prices"]
        held = held[held["symbol"].isin(features["symbol"].unique())][["date", "symbol", "adj_close"]]
        kind = plan["model"]
        extra = ml.S7 if plan.get("variant") == "s7" else {}
        grid = [g for g in ml.param_grid() if g[0] == kind]
        out = ml.walk_forward(features, held, self.ml_cfg, grid=grid, mapper=pipeline.pmap,
                              start=self.ml_cfg["start"], **extra)
        return out[f"scores_{kind}"]

    def registered(self, plan):
        name, data = plan["name"], self.data[plan["group"]]
        if plan["group"] == "crypto":
            first = data["prices"]["date"].min() + pd.Timedelta(days=plans.MA_DAYS)
            start = max(first, io.holdout_start() - pd.DateOffset(years=WARMUP_YEARS))
            return "crypto", models.crypto_plan(name, data, start)
        stocks = models.Stocks(data, self.bundle("stocks"))
        if name == "S5":
            return "stocks", stocks.scored(stocks.bundle["scores"], "equal", 50)
        return ("index" if name == "S4" else "stocks"), stocks.plan(name)

    def weights(self, plan):
        """(nguồn giá, weights)."""
        market, kind = plan["group"], plan["kind"]
        data = self.data[market]
        if kind == "plan":  # phương án đăng ký trong PHUONG_AN_F0.md: S1-S5, C1-C4
            return self.registered(plan)
        if kind == "benchmark":
            symbol = data["benchmark"]["symbol"].iloc[0]
            return ("index" if market == "stocks" else "crypto"), models.buy_once(data["benchmark"]["date"].min(),
                                                                                  symbol)
        if kind in ("ml", "formula"):
            if market == "crypto":
                if kind == "ml":
                    raise ValueError("crypto không dùng ML")
                return "crypto", pipeline.strategy_weights("crypto", plan["method"], data, self.bundle("crypto"))[0]
            bundle = self.bundle("stocks")
            scores = self.ml_scores(plan) if kind == "ml" else bundle["scores"]
            return "stocks", models.formula_weights(scores, data, bundle, plan["method"], plan.get("n_holdings"))
        if kind == "trend" and market == "crypto":
            calendar = data["prices"]["date"]
            first = calendar.min() + pd.Timedelta(days=plans.MA_DAYS)
            start = max(first, io.holdout_start() - pd.DateOffset(years=WARMUP_YEARS))
            dates = plans.weekly_dates(calendar, start)
            return "crypto", plans.coin_filter(data["prices"], dates, plan["symbols"])
        raise ValueError(f"{plan['id']}: loại {kind} chưa hỗ trợ cho {market}")


def _equity(source, weights, data, factors, cost):
    """Đường vốn từ lần tín hiệu khoảng WARMUP_YEARS trước mốc."""
    cut = io.holdout_start()
    before = weights.loc[weights["signal_date"] < cut, "signal_date"]
    if before.empty:
        raise ValueError("không có tín hiệu nào trước mốc để nạp vị thế")
    start = max(cut - pd.DateOffset(years=WARMUP_YEARS), weights["signal_date"].min())
    earlier = before[before <= start]
    start = earlier.max() if len(earlier) else before.min()
    market = "crypto" if source == "crypto" else "stocks"
    if source == "index":
        prices = data["stocks"]["benchmark"].assign(volume=1e15)
    else:
        prices = data[market]["prices"]
    rate = daily_rf(factors, pd.DatetimeIndex(prices["date"].unique()).sort_values(), PERIODS[market])
    result = run_backtest(weights[weights["signal_date"] >= start], prices, cost,
                          cost["initial_capital_usd"], market=pipeline.ENGINE_MARKET[market], cash_rate=rate)
    return result.equity.set_index("date")["equity"]


def _fee_rates(cost):
    s, c = cost["stocks"], cost["crypto_spot"]
    return {"stocks": (s["half_spread_bps"] + s["commission_bps"] + s["sec_fee_sell_bps"] / 2) / 1e4,
            "crypto": (c["half_spread_bps"] + c["commission_bps"]) / 1e4}


def simulate(plan_list, data, ml_cfg):
    """{kịch bản: {id: đường vốn đầy đủ (gồm đoạn nạp)}}."""
    builder, factors = _Builder(data, ml_cfg), data["factors"]
    costs = pipeline.scenario_costs()
    built = {p["id"]: builder.weights(p) for p in plan_list if p["kind"] != "mix"}
    groups = {p["id"]: p["group"] for p in plan_list}
    out = {}
    for scenario in models.SCENARIOS:
        cost = costs[scenario]
        curves = {name: _equity(source, w, data, factors, cost) for name, (source, w) in built.items()}
        rates = _fee_rates(cost)
        for p in (p for p in plan_list if p["kind"] == "mix"):
            parts = list(p.get("risk_parity") or p["weights"])
            chosen = {k: curves[k] for k in parts}
            targets = dict(p["weights"]) if "weights" in p else {k: 1 / len(parts) for k in parts}
            # lịch phiên cổ phiếu, từ khi mọi phần đã có vốn
            index = next(curves[k] for k in curves if groups[k] == "stocks")
            dates = index.index[index.index >= max(c.index.min() for c in chosen.values())]
            rf = daily_rf(factors, dates, 252)
            curves[p["id"]] = plans.combine(chosen, targets, {k: rates[groups[k]] for k in parts}, dates, rf,
                                            vol_window=p.get("window")) * cost["initial_capital_usd"]
        out[scenario] = curves
    return out


def measure(curves, plan_list, factors):
    """Bảng chỉ số đo từ phiên cuối trước mốc (điểm gốc) đến hết dữ liệu."""
    cut = io.holdout_start()

    def after(equity):
        base = equity.index[equity.index < cut][-1]
        return equity[equity.index >= base]

    bench = {}
    for p in plan_list:
        if p.get("benchmark") or p["kind"] == "benchmark":
            bench.setdefault(p["group"], p["id"])
    rows, series = [], {}
    for p in plan_list:
        group, periods = p["group"], PERIODS[p["group"]]
        equity = after(curves["base"][p["id"]])
        stressed = after(curves["cost2x"][p["id"]])
        rf = daily_rf(factors, equity.index, periods)
        s = performance(equity, periods, rf)
        excess = equity.pct_change().dropna() - rf.iloc[1:]
        other = after(curves["base"][bench[group]])
        base_excess = other.pct_change().dropna() - daily_rf(factors, other.index, periods).iloc[1:]
        boot = bootstrap_sharpe(excess, periods, None if p["id"] == bench[group] else base_excess,
                                block=BLOCK[group])
        rows.append({"group": group, "id": p["id"], "label": p["label"], "from": str(equity.index[0].date()),
                     "to": str(equity.index[-1].date()), "total_return": s["total_return"], "cagr": s["cagr"],
                     "volatility": s["volatility"], "sharpe": s["sharpe"], "sharpe_low": boot["low"],
                     "sharpe_high": boot["high"], "diff": boot.get("diff"), "diff_low": boot.get("diff_low"),
                     "diff_high": boot.get("diff_high"), "max_drawdown": s["max_drawdown"],
                     "sharpe_2x": performance(stressed, periods,
                                              daily_rf(factors, stressed.index, periods))["sharpe"],
                     "benchmark": p["id"] == bench[group]})
        series[p["id"]] = equity / equity.iloc[0] * 10000
    return pd.DataFrame(rows), pd.DataFrame(series)


COLUMNS = {"label": "Phương án", "total_return": "Lãi cả đoạn", "cagr": "Lãi/năm", "sharpe": "Sharpe",
           "sharpe_low": "Sharpe: thấp", "sharpe_high": "Sharpe: cao", "diff": "Chênh so mốc",
           "diff_low": "Chênh: thấp", "diff_high": "Chênh: cao", "max_drawdown": "Giảm sâu nhất",
           "sharpe_2x": "Sharpe (phí x2)"}
from . import style

GROUP_NAMES = {"stocks": "Cổ phiếu Mỹ", "crypto": "Crypto", "mixed": "Phối hợp"}
SYSTEM = {"stocks": "ridge_optimize", "crypto": "C2", "mixed": "P2"}  # phương án của hệ thống, như trang Tóm tắt
COLORS = {**{i: "#257de0" for i in SYSTEM.values()}, "formula_equal": "#f47230", "crypto_formula_equal": "#f47230",
          "lgbm_inverse_vol": "#00b894"}  # cùng màu với trang Tóm tắt


def last_run():
    """(thư mục kết quả, dòng sổ) của lần chạy xong gần nhất. Chỉ đọc."""
    ledger = read_ledger()
    done = ledger[ledger["status"] == "xong"] if len(ledger) else ledger
    if not len(done):
        raise FileNotFoundError(f"Sổ holdout {ledger_path()} chưa có lần chạy nào xong.")
    meta = done.iloc[-1].to_dict()
    return ledger_path().parent / meta["folder"], meta


def rerender(out_dir=ROOT / "report"):
    """Dựng lại holdout.html từ số đã lưu; không tính lại, không ghi sổ."""
    folder, meta = last_run()
    table = pd.read_csv(folder / "holdout.csv", dtype={"id": str})
    equity = pd.read_csv(folder / "equity.csv", index_col="date", parse_dates=True)
    return render(table, equity, meta, Path(out_dir) / "holdout.html")


def verdicts(table):
    """Kết luận một dòng mỗi nhóm: phương án của hệ thống so với mốc."""
    lines = []
    for group, t in table.groupby("group", sort=False):
        t = t.set_index("id")
        bench = t[t["benchmark"].astype(bool)]
        if SYSTEM.get(group) not in t.index or bench.empty:
            continue
        mine, ref = t.loc[SYSTEM[group]], bench.iloc[0]
        word = "hơn mốc" if mine["total_return"] > ref["total_return"] else "THUA mốc"
        loss = ", nhưng vẫn lỗ" if mine["total_return"] < 0 else ""
        unsure = "; chưa phân biệt được với may rủi" if mine["diff_low"] < 0 < mine["diff_high"] else ""
        lines.append(f"<li><b>{GROUP_NAMES[group]}: {word}{loss}.</b> Hệ thống {mine['total_return']:+.1%}, mốc "
                     f"{ref['total_return']:+.1%}{unsure}.</li>")
    return f"<div class='verdict'><ul>{''.join(lines)}</ul></div>" if lines else ""


def render(table, equity, meta, path):
    import plotly.graph_objects as go

    record = (f"<h3>Sổ lần chạy</h3><p class='note'>Chạy lúc {meta['time']}"
              f"{' (lúc đó repo có file ghi chép chưa commit)' if meta['dirty'] == 'True' else ''}, hash cấu "
              f"hình {meta['config']}. Lần chạy thứ {meta['run']}"
              f"{'; lý do chạy lại: ' + meta['reason'] if meta['reason'] else ''}.</p>"
              f"<p class='note'>Lãi phi rủi ro (cho tiền mặt và Sharpe) công bố đến {meta['rf_to']}; sau ngày đó giữ "
              "nguyên mức cuối.</p>")
    body = [f"<p class='note'>Đoạn để riêng, từ {io.holdout_start():%d/%m/%Y}: cách làm được chốt trước, rồi mới mở "
            "đoạn này đúng một lần.</p>" + verdicts(table) +
            "<p class='warn'><b>24 tháng là rất ngắn.</b> Khoảng 95% của Sharpe rộng cỡ ±1,4, nên hầu hết chênh lệch "
            "so mốc không phân biệt được với may rủi. Đoạn này không dùng để chọn lại phương án. Kết quả cũng đã "
            "trừ phí, chưa trừ thuế; mã đã rời sàn thiếu giá làm phương án chọn cổ phiếu đẹp hơn thực.</p>"]
    for group, t in table.groupby("group", sort=False):
        t = t.assign(label=[style.label(i, text) for i, text in zip(t["id"], t["label"])])
        shown = t[list(COLUMNS)].rename(columns=COLUMNS)
        body.append(f"<h2>{GROUP_NAMES[group]}</h2><p class='note'>{pd.Timestamp(t['from'].iloc[0]):%d/%m/%Y} đến "
                    f"{pd.Timestamp(t['to'].iloc[0]):%d/%m/%Y}.</p>"
                    + html_table(shown, ["Lãi cả đoạn", "Lãi/năm", "Giảm sâu nhất"]))
        fig = go.Figure()
        for _, row in t.iterrows():
            e = equity[row["id"]].dropna()
            fig.add_scatter(x=e.index, y=e.to_numpy(), name=row["label"],
                            line={"dash": "dash", "color": "#888888"} if row["benchmark"]
                            else {"width": 1.5, "color": COLORS.get(row["id"])})
        fig.update_layout(template="plotly_white", hovermode="x unified", height=460, separators=",.",
                          legend={"orientation": "h", "yanchor": "top", "y": -0.1},
                          margin={"l": 50, "r": 10, "t": 10, "b": 30})
        body.append("<h3>10.000 USD từ đầu đoạn</h3>"
                    + fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True}))
    return page("Kết quả kiểm cuối (24 tháng để riêng)", "".join(body) + record, path, plots=True)


def run_holdout(rerun_reason=None, out_dir=ROOT / "report", settings=None):
    """settings: (mục holdout, mục ml, hash) để test; mặc định đọc config."""
    plan_list, ml_cfg, config_hash = settings or locked_settings()
    plan_list = plan_list["plans"] if isinstance(plan_list, dict) else plan_list
    ledger = read_ledger()
    reason = (rerun_reason or "").strip()
    if len(ledger) and not reason:
        last = ledger.iloc[-1]
        raise HoldoutLocked(f"Holdout đã chạy lúc {last['time']} (commit {last['commit']}, sổ: {ledger_path()}). "
                            "Chỉ chạy lại khi có --rerun-reason \"lý do\".")
    markets = {p["group"] for p in plan_list if p["kind"] != "mix"}
    data = load_latest(markets)  # lỗi thiếu dữ liệu xảy ra trước khi ghi sổ
    commit, dirty = git_state()
    now = datetime.now()
    meta = {"time": now.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "dirty": str(dirty), "config": config_hash,
            "reason": reason, "run": str(len(ledger) + 1), "status": "bắt đầu",
            "folder": f"{len(ledger) + 1:02d}_{now:%Y%m%d_%H%M%S}"}
    ledger = pd.concat([ledger, pd.DataFrame([meta])], ignore_index=True)
    write_ledger(ledger)  # ghi trước: đã bắt đầu tính là đã mở holdout

    curves = simulate(plan_list, data, ml_cfg)
    table, equity = measure(curves, plan_list, data["factors"])
    meta["rf_to"] = f"{data['factors']['date'].max():%d/%m/%Y}"
    ledger.loc[ledger.index[-1], "rf_to"] = meta["rf_to"]
    folder = ledger_path().parent / meta["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "holdout.csv", index=False, float_format="%.6f")
    equity.rename_axis("date").to_csv(folder / "equity.csv", float_format="%.4f")
    render(table, equity, meta, folder / "holdout.html")
    path = render(table, equity, meta, Path(out_dir) / "holdout.html")
    table.to_csv(Path(out_dir) / "holdout.csv", index=False, float_format="%.6f")
    ledger.loc[ledger.index[-1], "status"] = "xong"
    write_ledger(ledger)
    return path, table
