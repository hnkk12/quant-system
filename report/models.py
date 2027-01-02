"""Đợt E2 (ML) và F0 (so phương án): chạy đủ phương án đã đăng ký, ghi experiments.csv, xuất models.html.

Mọi dữ liệu đọc qua data.io nên bị cắt trước mốc holdout.
"""
import copy
import hashlib
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from alpha import ml, plans
from alpha.analysis import newey_west_t
from data import io
from data.config import ROOT, cache_dir, data_dir, load_config
from evaluation.attribution import contributions
from evaluation.metrics import daily_rf, performance, trading
from evaluation.statistics import bootstrap_sharpe, deflated_sharpe, log_trials, pbo
from portfolio.construct import METHODS, build_weights

from . import pipeline, style
from .build import html_table, page

START = {"stocks": pd.Timestamp("2019-12-31"), "crypto": pd.Timestamp("2018-04-30")}
FULL_START = pd.Timestamp("2015-03-31")
PERIODS = {"stocks": 252, "crypto": 365, "mixed": 252}
BLOCK = {"stocks": 21, "crypto": 30, "mixed": 21}
SCENARIOS = ("base", "cost2x")
BENCH = {"stocks": "sp500", "crypto": "btc", "mixed": "6040"}
GROUPS = {"stocks": "Cổ phiếu Mỹ", "crypto": "Crypto", "mixed": "Phối hợp cổ phiếu và crypto"}
LABELS = style.NAMES
FEATURE_WORDS = {"mom_12_1": "đà tăng 12-1 tháng", "mom_12": "lãi 12 tháng", "mom_6": "lãi 6 tháng",
                 "mom_3": "lãi 3 tháng", "mom_1": "lãi 1 tháng", "rev_growth": "tăng trưởng doanh thu",
                 "rev_1": "đảo chiều ngắn hạn", "vol": "biến động", "beta": "beta", "adv": "thanh khoản",
                 "roe": "lãi trên vốn", "gross_margin": "biên gộp", "op_margin": "biên hoạt động",
                 "net_margin": "biên ròng", "fcf_margin": "biên dòng tiền", "accruals": "lãi chưa thành tiền",
                 "ep": "lợi nhuận/giá", "bp": "giá trị sổ sách/giá"}
REFERENCES = ("ADV_equal", "ADV_inverse_vol")  # không phải phương án: không được chọn, không tính lần thử
PHASES = {
    "stocks": {"COVID rơi (02-03/2020)": ("2020-02-19", "2020-03-23"), "Hồi phục 2020-2021": ("2020-03-24", "2021-12-31"),
               "Giảm 2022": ("2022-01-01", "2022-12-31"), "Tăng 2023-2024": ("2023-01-01", "2024-12-23")},
    "crypto": {"Giảm 2018": ("2018-04-30", "2018-12-31"), "2019": ("2019-01-01", "2019-12-31"),
               "Tăng 2020-2021": ("2020-01-01", "2021-12-31"), "Giảm 2022": ("2022-01-01", "2022-12-31"),
               "Tăng 2023-2024": ("2023-01-01", "2024-12-23")}}
PHASES["mixed"] = PHASES["stocks"]


# ---------- chạy backtest ----------

@lru_cache(maxsize=None)
def _prices(source):
    if source == "stocks":
        return io.load_prices("stocks")
    if source == "crypto":
        return io.load_prices("crypto_spot")
    bench = io.load_benchmark("stocks").copy()
    bench["volume"] = 1e15  # chỉ số không có khối lượng
    return bench


def run_one(source, weights, scenarios=SCENARIOS):
    """{kịch bản: (đường vốn, turnover và chi phí)}."""
    market = "crypto" if source == "crypto" else "stocks"
    costs = pipeline.scenario_costs()
    runs = pipeline.evaluate(market, weights, _prices(source), scenarios={s: costs[s] for s in scenarios})
    return {s: (r.equity.set_index("date")["equity"], trading(r)) for s, r in runs.items()}


def run_many(specs, start=None, scenarios=SCENARIOS):
    """specs: {tên: (nguồn giá, weights)}; start: chỉ giữ tín hiệu từ ngày này."""
    names = list(specs)
    tasks = []
    for name in names:
        source, w = specs[name]
        tasks.append((source, w if start is None else w[w["signal_date"] >= start], scenarios))
    return dict(zip(names, pipeline.pmap(run_one, tasks)))


# ---------- tỷ trọng ----------

def formula_weights(scores, data, bundle, method, n=None):
    """Đúng cách xây của công thức gốc, cho một bảng điểm bất kỳ (công thức hoặc ML), cân hàng quý."""
    cfg = None
    if n:
        strategy = copy.deepcopy(load_config("strategy"))
        strategy["stocks"].update(n_holdings=n, buffer_rank=round(n * 25 / 15))
        cfg = {"strategy": strategy, "risk": load_config("risk")}
    quarters = pipeline.rebalance_dates("stocks", data, scores, None)
    return build_weights(scores[scores["signal_date"].isin(quarters)], data["prices"], "stocks", method,
                         sectors=bundle["sectors"], benchmark=data["benchmark"], signal_dates=quarters,
                         config=cfg)[0]


class Stocks:
    def __init__(self, data=None, bundle=None):
        self.data = data or pipeline.load("stocks")
        self.bundle = bundle or pipeline.cached_features("stocks", self.data)
        self.features = self.bundle["features"]
        calendar = self.data["prices"]["date"]
        have = set(self.features["date"])
        self.month_ends = [d for d in pipeline.signal_dates(calendar, "M") if d in have and d >= FULL_START]
        self.quarters = [d for d in pipeline.signal_dates(calendar, "Q") if d in have and d >= FULL_START]
        self.market_up = plans.above_ma(self.data["benchmark"]).iloc[:, 0]
        self.calendar = pd.DatetimeIndex(calendar.unique()).sort_values()

    def plan(self, name, n=50):
        if name == "S1":
            return plans.top_equal(self.features, self.quarters, "vol", n, ascending=True)
        if name == "S2":
            return plans.top_equal(self.features, self.month_ends, "mom_12_1", n, market_up=self.market_up)
        if name == "S3":
            return plans.top_equal(self.features, self.quarters, "quality", n)
        if name == "S4":
            return plans.index_filter(self.data["benchmark"], self.month_ends)
        raise ValueError(name)

    def scored(self, scores, method, n=None):
        return formula_weights(scores, self.data, self.bundle, method, n)


def crypto_plan(name, data, start=START["crypto"], weekday=6, offset=0, n=10):
    """offset: dời ngày tín hiệu hàng tháng của C3 (số ngày)."""
    prices = data["prices"]
    weekly = plans.weekly_dates(prices["date"], start, weekday)
    if name == "C1":
        return plans.coin_filter(prices, weekly, [plans.BTC])
    if name == "C2":
        return plans.coin_filter(prices, weekly, [plans.BTC, plans.ETH])
    if name == "C3":
        monthly = pipeline.signal_dates(prices["date"], "M", crypto=True) + pd.Timedelta(days=offset)
        monthly = monthly[(monthly >= start) & (monthly <= prices["date"].max())]
        return plans.trend_basket(prices, monthly, load_config("data")["universe"]["crypto"],
                                  load_config("risk")["limits"]["crypto"], n)
    if name == "C4":
        return plans.vol_target(prices, weekly, target=load_config("risk")["limits"]["crypto"]["target_vol_annual"])
    raise ValueError(name)


def buy_once(date, symbol):
    return pd.DataFrame({"signal_date": [pd.Timestamp(date)], "symbol": symbol, "weight": 1.0})


# ---------- ML ----------

def ml_results(stocks):
    cfg = load_config("strategy")["ml"]
    h = hashlib.sha1(pipeline.cache_key("stocks").encode())
    h.update((ROOT / "alpha" / "ml.py").read_bytes())
    path = cache_dir() / "ml" / f"{h.hexdigest()[:16]}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    held = stocks.data["prices"]
    held = held[held["symbol"].isin(stocks.features["symbol"].unique())][["date", "symbol", "adj_close"]]
    out = ml.walk_forward(stocks.features, held, cfg, mapper=pipeline.pmap, start=cfg["start"])
    s7 = ml.walk_forward(stocks.features, held, cfg, grid=[g for g in ml.param_grid() if g[0] == "lgbm"],
                         mapper=pipeline.pmap, start=cfg["start"], **ml.S7)
    out["scores_s7"], out["choices_s7"] = s7["scores_lgbm"], s7["choices"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


# ---------- chỉ số ----------

def excess(equity, group, factors):
    r = equity.pct_change().dropna()
    return r - daily_rf(factors, r.index, PERIODS[group])


def table_of(runs, group, factors):
    """Một dòng mỗi phương án: chỉ số ở chi phí gốc và Sharpe, CAGR ở chi phí gấp đôi."""
    rows = []
    for name, result in runs.items():
        equity, trade = result["base"]
        periods = PERIODS[group]
        rf = daily_rf(factors, equity.index, periods)
        s = performance(equity, periods, rf)
        row = {"name": name, "cagr": s["cagr"], "volatility": s["volatility"], "sharpe": s["sharpe"],
               "max_drawdown": s["max_drawdown"], "final": equity.iloc[-1] / equity.iloc[0] * 10000,
               "turnover": trade.get("turnover", np.nan)}
        if "cost2x" in result:
            stressed = result["cost2x"][0]
            s2 = performance(stressed, periods, daily_rf(factors, stressed.index, periods))
            row |= {"cagr_2x": s2["cagr"], "sharpe_2x": s2["sharpe"]}
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


def choose(table, bench, candidates):
    """Quy tắc đã chốt. Trả (bảng có cột eligible, tên được chọn hoặc None, tên Sharpe cao nhất)."""
    b = table.loc[bench]
    eligible = (table["max_drawdown"] <= b["max_drawdown"] + 1e-12) & (table["sharpe_2x"] > b["sharpe_2x"])
    table = table.assign(eligible=eligible & table.index.isin(candidates))
    ok = table[table["eligible"]]
    chosen = ok["sharpe"].idxmax() if len(ok) else None
    return table, chosen, table.loc[candidates, "sharpe"].idxmax()


def reliability(table, runs, group, factors, trials):
    """Bootstrap chênh Sharpe so mốc, Deflated Sharpe trên mọi lần thử của nhóm, PBO trên mọi phương án."""
    bench = BENCH[group]
    base = excess(runs[bench]["base"][0], group, factors)
    rows = {}
    returns = {}
    for name in table.index:
        if name == bench:
            continue
        r = excess(runs[name]["base"][0], group, factors)
        returns[name] = r
        boot = bootstrap_sharpe(r, PERIODS[group], base, block=BLOCK[group])
        rows[name] = {"diff": boot["diff"], "diff_low": boot["diff_low"], "diff_high": boot["diff_high"],
                      "dsr": deflated_sharpe(r, trials["sharpe"], PERIODS[group])["dsr"]}
    # S6 trùng một đường ML, sp500 ở bảng phối hợp chỉ là tham chiếu: không tính vào PBO
    frame = pd.DataFrame({k: v for k, v in returns.items() if k not in ("S6", "sp500", *REFERENCES)})
    return table.join(pd.DataFrame(rows).T), pbo(frame), len(trials)


def phases(runs, group):
    rows = []
    for name, result in runs.items():
        equity = result["base"][0]
        row = {"name": name}
        for label, (start, end) in PHASES[group].items():
            part = equity[(equity.index >= start) & (equity.index <= end)]
            before = equity[equity.index < start]
            if len(before):
                part = pd.concat([before.iloc[-1:], part])
            row[label] = part.iloc[-1] / part.iloc[0] - 1 if len(part) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


def key_of(*parts):
    return hashlib.sha1(" ".join(map(str, parts)).encode()).hexdigest()[:10]


def trial_rows(table, market, stage, names):
    return [{"stage": stage, "market": market, "name": n,
             "config": key_of(n, START.get(market, START["stocks"]).date(), "cash=rf"),
             "sharpe": table.loc[n, "sharpe"], "cagr": table.loc[n, "cagr"],
             "max_drawdown": table.loc[n, "max_drawdown"]} for n in names]


# ---------- phối hợp ----------

def mixed_runs(stock_runs, crypto_runs, best_stock, best_crypto, factors):
    cfg = load_config("costs")
    s, c = cfg["stocks"], cfg["crypto_spot"]
    rate = {"stocks": (s["half_spread_bps"] + s["commission_bps"] + s["sec_fee_sell_bps"] / 2) / 1e4,
            "crypto": (c["half_spread_bps"] + c["commission_bps"]) / 1e4}
    out = {name: {} for name in ("6040", "sp500", "P1", "P2", "P3")}
    for scenario in SCENARIOS:
        mult = cfg["stress_multiplier"] if scenario == "cost2x" else 1
        index = stock_runs["sp500"][scenario][0]
        dates = index.index
        rf = daily_rf(factors, dates, 252)
        btc = crypto_runs["btc"][scenario][0]
        btc = btc[btc.index >= dates[0]]
        r_s, r_c = rate["stocks"] * mult, rate["crypto"] * mult

        def merge(curves, targets, rates, **kw):
            equity = plans.combine(curves, targets, rates, dates, rf, **kw) * 10000
            return equity, {}

        out["sp500"][scenario] = stock_runs["sp500"][scenario]
        out["6040"][scenario] = merge({"index": index}, {"index": 0.6}, {"index": r_s})
        out["P1"][scenario] = merge({"index": index, "btc": btc}, {"index": 0.8, "btc": 0.1},
                                    {"index": r_s, "btc": r_c})
        c2 = crypto_runs["C2"][scenario][0]
        out["P3"][scenario] = merge({"index": index, "c2": c2[c2.index >= dates[0]]}, {"index": 0.6, "c2": 0.1},
                                    {"index": r_s, "c2": r_c})
        a = stock_runs[best_stock][scenario][0]
        b = crypto_runs[best_crypto][scenario][0]
        out["P2"][scenario] = merge({"s": a, "c": b[b.index >= dates[0]]}, {"s": 0.5, "c": 0.5},
                                    {"s": r_s, "c": r_c}, vol_window=252)
    return out


# ---------- chẩn đoán (đánh giá G1) ----------

def ic_by_year(features, prices, scores):
    """IC hạng ngoài mẫu: tương quan hạng điểm và hạng lợi nhuận 3 tháng sau trong ngành, mỗi tháng."""
    cfg = load_config("strategy")["ml"]
    labels = ml.make_samples(features, prices, cfg["target_months"], cfg["start"])[["date", "symbol", "label"]]
    out = {}
    for name, table in scores.items():
        d = table.merge(labels, left_on=["signal_date", "symbol"], right_on=["date", "symbol"]).dropna()
        out[name] = pd.Series({date: g["score"].rank().corr(g["label"].rank()) for date, g in d.groupby("date")})
    monthly = pd.DataFrame(out)
    by_year = monthly.groupby(monthly.index.year).mean()
    months = monthly.groupby(monthly.index.year).size()
    by_year.index = [f"{y} ({n} tháng)" for y, n in months.items()]
    total = pd.DataFrame([monthly.mean(), monthly.apply(newey_west_t, lags=cfg["target_months"] - 1)],
                         index=["Cả giai đoạn", "t-stat"])
    return pd.concat([by_year, total])


def missing_share(data, dates):
    """Tỷ lệ thành viên chỉ số không có giá tại mỗi ngày cân, lấy trung bình."""
    close = data["prices"].pivot(index="date", columns="symbol", values="close")
    m = data["membership"]
    shares = []
    for date in dates:
        members = m[(m["start_date"] <= date) & (m["end_date"].isna() | (date < m["end_date"]))]["symbol"].unique()
        shares.append(1 - close.loc[date].reindex(members).notna().mean())
    return float(np.mean(shares))


def diagnostics(stocks, ml_out, g, start, factors):
    """Cho bản LightGBM đang xem: IC theo năm, đóng góp theo mã, bỏ 3 mã lãi nhất, khoảng thiên lệch sống sót."""
    name = g["chosen"] or g["best"]
    if not name.startswith(("lgbm", "ridge")):
        name = "lgbm_inverse_vol"
    kind, _, method = name.partition("_")
    scores = ml_out[f"scores_{kind}"]
    weights = stocks.scored(scores, method)
    weights = weights[weights["signal_date"] >= start]
    result = pipeline.evaluate("stocks", weights, stocks.data["prices"],
                               scenarios={"base": pipeline.scenario_costs()["base"]})["base"]
    pnl = contributions(result)[0]
    top = list(pnl.index[:3])
    rest = stocks.scored(scores[~scores["symbol"].isin(top)], method)
    without = table_of(run_many({"x": ("stocks", rest)}, start, ("base",)), "stocks", factors).loc["x"]
    share = missing_share(stocks.data, [d for d in stocks.quarters if d >= start])
    cagr = g["table"].loc[name, "cagr"]
    bounds = {x: ((1 + cagr) ** 0.25 - share * x) ** 4 - 1 for x in (0.05, 0.10, 0.25)}
    return {"name": name, "pnl": pnl, "top": top, "without": without, "share": share, "bounds": bounds,
            "ic": ic_by_year(stocks.features, stocks.data["prices"][["date", "symbol", "adj_close"]],
                             {"LightGBM": ml_out["scores_lgbm"], "Ridge": ml_out["scores_ridge"],
                              "S7": ml_out["scores_s7"]})}


def diagnostic_section(out):
    d, table = out["diag"], out["groups"]["stocks"]["table"]
    r, bench, ref = table.loc[d["name"]], table.loc["sp500"], table.loc["ADV_inverse_vol"]
    ic = d["ic"]
    model = {"lgbm": "LightGBM", "ridge": "Ridge"}[d["name"].split("_")[0]]
    total = ic.loc["Cả giai đoạn", model]
    adv = "hơn" if r["sharpe"] > ref["sharpe"] else "KHÔNG hơn"
    share = d["pnl"].head(3).sum() / d["pnl"].sum()
    bounds = ", ".join(f"thua thêm {x:.0%} mỗi quý thì còn {v:.1%}" for x, v in d["bounds"].items())
    body = (
        f"<h2>Trước khi tin kết quả cổ phiếu</h2><p>Xét bản {LABELS[d['name']]}.</p><ul>"
        f"<li><b>Mô hình có đoán được cổ phiếu nào sẽ tốt hơn không?</b> IC ngoài mẫu của {model} là {total:+.3f} "
        f"(t = {ic.loc['t-stat', model]:+.2f}; hai mô hình còn lại cũng quanh 0, xem bảng dưới); 0 nghĩa là không đoán được, |t| dưới 2 là không phân biệt "
        "được với 0. Phần lãi không chứng minh được là do mô hình xếp hạng giỏi.</li>"
        f"<li><b>Lãi tập trung:</b> 3 mã {', '.join(d['top'])} tạo {share:.0%} tổng lãi. Bỏ 3 mã này khỏi danh sách "
        f"chọn: lãi {d['without']['cagr']:.1%}/năm, Sharpe {d['without']['sharpe']:.2f} (mốc {bench['cagr']:.1%} và "
        f"{bench['sharpe']:.2f}). Đây là phép thử khắc nghiệt vì biết trước mã thắng.</li>"
        f"<li><b>So với cách làm ngây thơ:</b> mua 15 mã được giao dịch nhiều nhất cho lãi {ref['cagr']:.1%}/năm, "
        f"Sharpe {ref['sharpe']:.2f}. Mô hình {adv} rổ này (Sharpe {r['sharpe']:.2f}). Rổ này chỉ để tham chiếu, "
        "không phải gợi ý mua.</li>"
        f"<li><b>Thiếu mã đã rời sàn:</b> trung bình {d['share']:.1%} thành viên không có giá nên kết quả đẹp hơn thực. "
        f"Giả sử phần danh mục tương ứng {bounds} (mốc {bench['cagr']:.1%}). Đây là giả định, không phải số đo.</li>"
        f"<li><b>Chưa tính thuế.</b> Bản này mua bán {r['turnover']:.0%} danh mục mỗi năm, mốc chỉ "
        f"{bench['turnover']:.0%}; nếu bạn chịu thuế trên lãi đã chốt thì so sánh đang nghiêng về phía mô hình.</li>"
        "</ul>")
    t = ic.rename(columns={"S7": "LightGBM bỏ quy mô"}).rename_axis("Năm").reset_index()
    pnl = d["pnl"]
    c = pd.concat([pnl.head(10), pnl.tail(5)]).rename_axis("Mã").rename("Lãi lỗ (USD)").reset_index()
    return (body + "<h3>IC ngoài mẫu theo năm tín hiệu</h3>" + html_table(t, digits=3) +
            "<h3>Đóng góp theo mã: 10 mã lãi nhất và 5 mã lỗ nhất (vốn đầu 10.000 USD)</h3>" + html_table(c, digits=0))


# ---------- trang HTML ----------

COLUMNS = {"cagr": "Lãi/năm", "volatility": "Độ dao động", "sharpe": "Sharpe", "max_drawdown": "Giảm sâu nhất",
           "final": "10.000 USD thành", "cagr_2x": "Lãi/năm (phí x2)", "sharpe_2x": "Sharpe (phí x2)",
           "turnover": "Mua bán/năm", "diff": "Chênh Sharpe so mốc", "diff_low": "Chênh: thấp",
           "diff_high": "Chênh: cao", "dsr": "Deflated Sharpe", "eligible": "Đạt quy tắc"}
PERCENT = ["Lãi/năm", "Độ dao động", "Giảm sâu nhất", "Lãi/năm (phí x2)", "Mua bán/năm"]


def show(table, columns, extra_percent=()):
    t = table[[c for c in columns if c in table.columns]].copy()
    if "eligible" in t:
        t["eligible"] = t["eligible"].map({True: "có", False: "không"}).astype(object)
        t.loc[t.index.isin([*BENCH.values(), "sp500", *REFERENCES]), "eligible"] = "–"
    t.index = [style.label(i) for i in t.index]
    t = t.rename(columns=COLUMNS).rename_axis("Phương án").reset_index()
    return html_table(t, [*PERCENT, *extra_percent])


def equity_chart(runs, bench, shown):
    """Chỉ vẽ sẵn mốc và vài đường chính; các đường khác bấm tên trong chú giải để hiện."""
    fig = go.Figure()
    for name, result in runs.items():
        e = result["base"][0]
        line = {"color": "#888888", "width": 3, "dash": "dash"} if name == bench else {"width": 1.5}
        if name in shown:
            line["color"] = "#f47230" if name == "formula_equal" else "#00b894" if name.startswith("ADV") else "#257de0"
        fig.add_scatter(x=e.index, y=e.to_numpy(), name=LABELS.get(name, name), line=line,
                        visible=True if name == bench or name in shown else "legendonly")
    fig.update_layout(template="plotly_white", hovermode="x unified", height=620, separators=",.",
                      margin={"l": 50, "r": 10, "t": 10, "b": 30},
                      legend={"orientation": "h", "yanchor": "top", "y": -0.08})
    fig.update_yaxes(type="log")
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})


def verdict(group, g):
    table, chosen, best, bench = g["table"], g["chosen"], g["best"], BENCH[group]
    b = table.loc[bench]
    name = chosen or best
    r = table.loc[name]
    lines = []
    if chosen:
        lines.append(f"<b>Chọn: {LABELS[chosen]}.</b> Sharpe {r['sharpe']:.2f} so với mốc {b['sharpe']:.2f}; lãi "
                     f"{r['cagr']:.1%}/năm so với {b['cagr']:.1%}; lúc xấu nhất giảm {r['max_drawdown']:.0%} so với "
                     f"{b['max_drawdown']:.0%}.")
    else:
        lines.append(f"<b>Kết luận: giữ mốc.</b> Không phương án nào đạt quy tắc đã chốt. Phương án có Sharpe cao "
                     f"nhất là {LABELS[best]} ({r['sharpe']:.2f}; mốc {b['sharpe']:.2f}), lãi {r['cagr']:.1%}/năm "
                     f"(mốc {b['cagr']:.1%}), giảm sâu nhất {r['max_drawdown']:.0%} (mốc {b['max_drawdown']:.0%}).")
    if r["diff_low"] > 0:
        lines.append("Chênh lệch so mốc đủ lớn để khó là may rủi (khoảng 95% nằm trên 0).")
    else:
        lines.append(f"<b>Chưa có bằng chứng hơn mốc:</b> khoảng 95% của chênh Sharpe là {r['diff_low']:+.2f} đến "
                     f"{r['diff_high']:+.2f}, có chứa số âm. Với vài năm dữ liệu, mức hơn kém này có thể chỉ do may.")
    if chosen and r["cagr"] < b["cagr"]:
        lines.append("Lưu ý: phương án được chọn lãi ít hơn mốc; nó hơn ở chỗ ít rủi ro hơn cho mỗi đồng lãi.")
    lines.append(f"Xác suất overfit (PBO) khi chọn phương án đứng đầu trong số {g['n_plans']} phương án: "
                 f"{g['pbo']:.0%}. Số lần đã thử cho riêng nhóm này: {g['n_trials']}.")
    if group == "mixed":
        a, c = g["parts"]
        lines.append(f"Phương án ghép theo rủi ro dùng {LABELS[a]} và {LABELS[c]}: hai phần này được chọn bằng chính giai đoạn đang so, nên "
                     "số của nó lạc quan hơn thực tế có thể đạt. 2020-2024 cũng là giai đoạn crypto rất thuận.")
    return "<p>" + " ".join(lines) + "</p>"


def group_section(group, g):
    table = g["table"]
    bench = BENCH[group]
    start, end = g["runs"][bench]["base"][0].index[[0, -1]]
    body = [f"<h2>{GROUPS[group]}</h2><p class='note'>{start:%d/%m/%Y} đến {end:%d/%m/%Y}, sau phí.</p>",
            verdict(group, g), "<h3>Bảng so sánh</h3>",
            show(table.sort_values("sharpe", ascending=False),
                 ["cagr", "volatility", "sharpe", "max_drawdown", "final", "cagr_2x", "sharpe_2x", "turnover",
                  "eligible"]),
            "<h3>Độ tin cậy</h3>",
            show(table.drop(index=bench).sort_values("sharpe", ascending=False),
                 ["sharpe", "diff", "diff_low", "diff_high", "dsr"]),
            "<h3>Đường vốn từ 10.000 USD (thang log; bấm tên để hiện thêm đường)</h3>",
            equity_chart(g["runs"], bench, {g["chosen"] or g["best"], "formula_equal", "ADV_inverse_vol"}),
            "<h3>Lãi lỗ theo giai đoạn thị trường</h3>",
            show(g["phases"], list(PHASES[group]), list(PHASES[group]))]
    if "S6" in table.index:
        twin = [n for n in table.index if n != "S6" and np.isclose(table.at[n, "final"], table.at["S6", "final"])]
        if twin:
            body.insert(3, f"<p class='note'>\"{LABELS['S6']}\" trùng \"{style.label(twin[0])}\": liệt kê hai lần vì "
                           "được đăng ký riêng trước khi chạy.</p>")
    if g.get("robust") is not None:
        body += [f"<h3>Độ bền (chỉ để tham khảo, không dùng để chọn lại)</h3>",
                 show(g["robust"], ["cagr", "sharpe", "max_drawdown", "final"])]
    return "".join(body)


def ml_section(out):
    e2, choices = out["e2"], out["ml"]["choices"]
    rows = []
    for method in METHODS:
        f = e2.loc[f"formula_{method}"]
        for kind in ml.MODELS:
            m = e2.loc[f"{kind}_{method}"]
            ok = m["sharpe"] > f["sharpe"] and m["max_drawdown"] <= f["max_drawdown"]
            rows.append(f"<li>{LABELS[f'{kind}_{method}']}: Sharpe {m['sharpe']:.2f} so công thức {f['sharpe']:.2f}, "
                        f"giảm sâu nhất {m['max_drawdown']:.1%} so {f['max_drawdown']:.1%}: "
                        f"{'đủ điều kiện thay công thức' if ok else 'KHÔNG thay công thức'}.</li>")
    c = choices.assign(train_end=choices["train_end"].dt.strftime("%m/%Y"),
                       label_end=choices["label_end"].dt.strftime("%m/%Y"),
                       test_start=choices["test_start"].dt.strftime("%m/%Y"), year=choices["year"].astype(str))
    c = c.assign(model=c["model"].map({"lgbm": "LightGBM", "ridge": "Ridge"}),
                 params=c["params"].map(lambda v: str(v).strip("{}").replace("'", "").replace(": ", " = ")))
    c = c.drop(columns="set").rename(columns={
        "year": "Năm test", "model": "Mô hình", "params": "Tham số chọn", "val_ic": "Rank IC kiểm định",
        "train_end": "Train tới", "label_end": "Nhãn tới", "test_start": "Test từ"})
    return ("<h2>Học máy so với công thức (cổ phiếu, ngoài mẫu)</h2><p class='note'>Đặc trưng tài chính có đủ từ "
            "01/2015, cần ít nhất 4 năm để học, nên năm kiểm đầu tiên là 2020.</p><p class='warn'>\"Thay công thức\" chỉ "
            "nghĩa là đỡ tệ hơn công thức gốc, KHÔNG nghĩa là hơn S&amp;P 500 hay đoán được cổ phiếu.</p><ul>" + "".join(rows) + "</ul>"
            + html_table(c, digits=3))


def render(out, path):
    intro = (
        "<p class='note'>Mô phỏng trên quá khứ, trước 24/12/2024 (24 tháng gần nhất để riêng, chỉ mở một lần, xem trang Kiểm cuối). Không phải "
        "khuyến nghị mua bán. Mã đã rời sàn thiếu giá nên kết quả chọn cổ phiếu có thể đẹp hơn thực tế. Tiền mặt "
        "được giả định hưởng lãi phi rủi ro.</p><details><summary><b>Cách đọc</b></summary><ul>"
        "<li><b>Lãi/năm</b>: lãi kép trung bình. <b>Giảm sâu nhất</b>: rơi nhiều nhất từ đỉnh xuống đáy.</li>"
        "<li><b>Sharpe</b>: lãi (trừ lãi gửi tiền) trên mỗi đơn vị dao động; càng cao càng tốt.</li>"
        "<li><b>Đạt quy tắc</b>: giảm sâu không tệ hơn mốc và vẫn có Sharpe hơn mốc khi phí gấp đôi.</li>"
        "<li><b>Chênh Sharpe thấp/cao</b>: khoảng tin cậy 95%; chứa 0 nghĩa là chưa phân biệt được với may rủi.</li>"
        "<li><b>PBO</b>: khả năng phương án đứng đầu trên quá khứ lại thuộc nửa kém về sau.</li></ul></details>")
    body = intro + "<h2>Tóm tắt</h2>" + "".join(
        f"<h3>{GROUPS[k]}</h3>{verdict(k, out['groups'][k])}" for k in GROUPS)
    body += diagnostic_section(out)
    body += "".join(group_section(k, out["groups"][k]) for k in GROUPS) + ml_section(out)
    body += ("<h2>Cổ phiếu 2015-2024 (tham khảo, không có ML, không dùng để chọn)</h2>"
             + show(out["full"].sort_values("sharpe", ascending=False),
                    ["cagr", "volatility", "sharpe", "max_drawdown", "final", "cagr_2x", "sharpe_2x"]))
    if out.get("reasons") is not None:
        r = out["reasons"].head(15)[["symbol", "score", "reasons"]].copy()
        r["reasons"] = r["reasons"].str.replace(r"\b(" + "|".join(FEATURE_WORDS) + r")\b",
                                                lambda m: FEATURE_WORDS[m[1]], regex=True)
        body += ("<h2>Lý do từng mã (ML, tín hiệu mới nhất trước holdout)</h2>" + html_table(
            r.rename(columns={"symbol": "Mã", "score": "Điểm", "reasons": "Kéo điểm lên"}), digits=3))
    return page("So mọi phương án trên quá khứ", body, path, plots=True)


# ---------- chạy tất cả ----------

def run_models(out_dir=ROOT / "report", experiments=ROOT / "experiments.csv"):
    factors = io.load_factors()
    stocks = Stocks()
    crypto = pipeline.load("crypto")
    crypto_bundle = pipeline.cached_features("crypto", crypto)
    ml_out = ml_results(stocks)
    start, start_c = START["stocks"], START["crypto"]

    # cổ phiếu: công thức, ML (3 cách xây), S1-S5
    specs = {"sp500": ("index", buy_once(FULL_START, stocks.data["benchmark"]["symbol"].iloc[0]))}
    for method in METHODS:
        specs[f"formula_{method}"] = ("stocks", stocks.scored(stocks.bundle["scores"], method))
    for name in ("S1", "S2", "S3"):
        specs[name] = ("stocks", stocks.plan(name))
    specs["S4"] = ("index", stocks.plan("S4"))
    specs["S5"] = ("stocks", stocks.scored(stocks.bundle["scores"], "equal", 50))
    full = run_many(specs, FULL_START)
    for kind in ml.MODELS:
        for method in METHODS:
            specs[f"{kind}_{method}"] = ("stocks", stocks.scored(ml_out[f"scores_{kind}"], method))
    specs["S7"] = ("stocks", stocks.scored(ml_out["scores_s7"], "inverse_vol"))
    quarters = [d for d in stocks.quarters if d >= start]
    for method in ("equal", "inverse_vol"):
        specs[f"ADV_{method}"] = ("stocks", plans.top_adv(stocks.features, quarters, 15, method == "inverse_vol"))
    bench_name = stocks.data["benchmark"]["symbol"].iloc[0]
    common = {**specs, "sp500": ("index", buy_once(start, bench_name))}
    stock_runs = run_many(common, start)
    best_ml = max(ml.MODELS, key=lambda k: table_of({"x": stock_runs[f"{k}_equal"]}, "stocks", factors)["sharpe"]["x"])
    stock_runs["S6"] = stock_runs[f"{best_ml}_equal"]

    # 16 bộ tham số, mỗi bộ một lần thử (không dùng để chọn)
    sets = run_many({f"{ml_out['grid'][n][0]}_set{n}": ("stocks", stocks.scored(s, "equal"))
                     for n, s in ml_out["trials"].items()}, start, ("base",))
    set_table = table_of(sets, "stocks", factors)

    # crypto
    coin = crypto["benchmark"]["symbol"].iloc[0]
    cspecs = {"btc": ("crypto", buy_once(start_c, coin))}
    for method in METHODS:
        cspecs[f"formula_{method}"] = ("crypto", pipeline.strategy_weights("crypto", method, crypto, crypto_bundle)[0])
    for name in ("C1", "C2", "C3", "C4"):
        cspecs[name] = ("crypto", crypto_plan(name, crypto))
    crypto_runs = run_many(cspecs, start_c)

    groups = {}
    for group, runs in (("stocks", stock_runs), ("crypto", crypto_runs)):
        table = table_of(runs, group, factors)
        candidates = [n for n in table.index if n != BENCH[group] and n not in REFERENCES]
        table, chosen, best = choose(table, BENCH[group], candidates)
        groups[group] = {"runs": runs, "table": table, "chosen": chosen, "best": best}

    best_s = groups["stocks"]["chosen"] or groups["stocks"]["best"]
    best_c = groups["crypto"]["chosen"] or groups["crypto"]["best"]
    runs = mixed_runs(stock_runs, crypto_runs, best_s, best_c, factors)
    table, chosen, best = choose(table_of(runs, "mixed", factors), "6040", ["P1", "P2", "P3"])
    groups["mixed"] = {"runs": runs, "table": table, "chosen": chosen, "best": best, "parts": (best_s, best_c)}

    # độ bền
    groups["stocks"]["robust"] = robustness_stocks(stocks, ml_out, best_s, best_ml, start, factors)
    groups["crypto"]["robust"] = robustness_crypto(crypto, crypto_bundle, best_c, start_c, factors)
    groups["mixed"]["robust"] = None

    # sổ lần thử
    rows = trial_rows(groups["stocks"]["table"], "stocks", "E2",
                      [f"{k}_{m}" for k in ml.MODELS for m in METHODS])
    rows += trial_rows(set_table, "stocks", "E2", list(set_table.index))
    rows += trial_rows(groups["stocks"]["table"], "stocks", "F0", [f"S{i}" for i in range(1, 8)])
    rows += trial_rows(groups["crypto"]["table"], "crypto", "F0", [f"C{i}" for i in range(1, 5)])
    rows += trial_rows(groups["mixed"]["table"], "mixed", "F0", ["P1", "P2", "P3"])
    for group in ("stocks", "crypto"):
        r = groups[group]["robust"]
        rows += trial_rows(r, group, "robustness", list(r.index))
    trials = log_trials(experiments, rows)

    for group, g in groups.items():
        g["table"], overfit, g["n_trials"] = reliability(g["table"], g["runs"], group, factors,
                                                         trials if group == "mixed"  # phối hợp dựa trên mọi lần thử
                                                         else trials[trials["market"] == group])
        g["pbo"] = overfit["pbo"]
        g["n_plans"] = len(g["table"].index.difference([BENCH[group], "S6", "sp500", *REFERENCES]))
        g["phases"] = phases(g["runs"], group)

    e2 = groups["stocks"]["table"]
    reasons = None
    last = ml_out["choices"].query("model == @best_ml").iloc[-1]
    cfg = load_config("strategy")["ml"]
    detail = ml.latest_reasons(stocks.features, stocks.data["prices"][["date", "symbol", "adj_close"]], cfg,
                               best_ml, ml_out["grid"][int(last["set"])][1], start=cfg["start"])
    results = data_dir() / "processed" / "results"
    results.mkdir(parents=True, exist_ok=True)
    detail.to_parquet(results / "ml_reasons.parquet", index=False)
    replaces = any(e2.loc[f"{best_ml}_{m}", "sharpe"] > e2.loc[f"formula_{m}", "sharpe"]
                   and e2.loc[f"{best_ml}_{m}", "max_drawdown"] <= e2.loc[f"formula_{m}", "max_drawdown"]
                   for m in METHODS)
    if replaces:
        reasons = detail

    diag = diagnostics(stocks, ml_out, groups["stocks"], start, factors)
    out = {"diag": diag, "groups": groups, "e2": e2, "ml": ml_out, "best_ml": best_ml, "sets": set_table,
           "full": table_of(full, "stocks", factors), "reasons": reasons}
    for group, g in groups.items():
        g["table"].to_csv(results / f"f0_{group}.csv", float_format="%.4f")
        curves = pd.DataFrame({name: result["base"][0] for name, result in g["runs"].items()})
        curves.rename_axis("date").to_csv(results / f"f0_equity_{group}.csv", float_format="%.4f")
    out["path"] = render(out, Path(out_dir) / "models.html")
    return out


def robustness_stocks(stocks, ml_out, best, best_ml, start, factors):
    """10/15/20/50 mã và dời ngày cân 5, 10 phiên cho bản đứng đầu và công thức gốc."""
    scores = {"formula": stocks.bundle["scores"], "ridge": ml_out["scores_ridge"], "lgbm": ml_out["scores_lgbm"]}
    targets = list(dict.fromkeys([best, "formula_equal"]))
    specs = {}
    for name in targets:
        if name == "S6":
            name = f"{best_ml}_equal"
        kind, _, method = name.partition("_")
        if kind in scores:
            build = lambda n, k=kind, m=method: stocks.scored(scores[k], m, n)
            default, source = 15, "stocks"
        elif name == "S5":
            build = lambda n: stocks.scored(scores["formula"], "equal", n)
            default, source = 50, "stocks"
        elif name == "S4":
            build = lambda n: stocks.plan("S4")
            default, source = None, "index"
        else:
            build = lambda n, k=name: stocks.plan(k, n)
            default, source = 50, "stocks"
        if default:
            for n in (10, 15, 20, 50):
                if n != default:
                    specs[f"{name}: {n} mã"] = (source, build(n))
        base = build(default)
        for k in (5, 10):
            specs[f"{name}: cân muộn {k} phiên"] = (source, plans.shift_dates(base, stocks.calendar, k))
    return table_of(run_many(specs, start, ("base",)), "stocks", factors)


def robustness_crypto(data, bundle, best, start, factors):
    specs = {}
    for name in dict.fromkeys([best, "formula_equal"]):
        if name in ("C1", "C2", "C4"):
            for day, label in ((1, "thứ Ba"), (3, "thứ Năm")):
                specs[f"{name}: cân {label}"] = ("crypto", crypto_plan(name, data, start, weekday=day))
        elif name == "C3":
            for n in (5, 15):
                specs[f"C3: top {n}"] = ("crypto", crypto_plan(name, data, start, n=n))
            for k in (7, 14):
                specs[f"C3: cân muộn {k} ngày"] = ("crypto", crypto_plan(name, data, start, offset=k))
        else:
            method = name.partition("_")[2]
            base = pipeline.strategy_weights("crypto", method, data, bundle)[0]
            for k in (7, 14):
                specs[f"{name}: cân muộn {k} ngày"] = ("crypto", plans.shift_dates(base, data["prices"]["date"], k))
    return table_of(run_many(specs, start, ("base",)), "crypto", factors)
