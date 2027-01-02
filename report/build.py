"""research.html, backtest.html, risk.html (tự chứa, mở được bằng file:// khi không có mạng)."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from alpha.analysis import forward_returns, ic_summary, quantiles, signal_correlation
from data.config import ROOT
from evaluation.metrics import drawdown
from portfolio.construct import METHODS

from . import analytics, english, style
from .pipeline import (CAPITALS, SCENARIOS, TABLES, backtest_all, cached_features, futures_study, load, pmap,
                       run_capacity)
from data import io

OUT = ROOT / "report"
MARKETS = {"stocks": "Cổ phiếu Mỹ", "crypto": "Crypto spot"}
NAMES = {"equal": "Chia đều", "inverse_vol": "Nghịch đảo biến động", "optimize": "Tối ưu", "benchmark": "Mốc",
         "all_members": "Tham chiếu: chia đều mọi thành viên"}
VARIANTS = {"btc": "BTC (spot)", "spot": "Spot chỉ long", "spot_matched": "Spot, chỉ coin có futures", "long_1x": "Futures long 1x", "long_2x": "Futures long 2x",
            "long_short_1x": "Futures long/short 1x", "long_short_2x": "Futures long/short 2x"}
STYLE = {"equal": ("#257de0", "solid"), "inverse_vol": ("#f47230", "solid"), "optimize": ("#00b894", "solid"),
         "benchmark": ("#888888", "dash"), "all_members": ("#6a4ce2", "dot"), "btc": ("#888888", "dash"),
         "spot": ("#257de0", "solid"), "spot_matched": ("#6a4ce2", "dot"), "long_1x": ("#f47230", "solid"), "long_2x": ("#00b894", "solid"),
         "long_short_1x": ("#f2a600", "solid"), "long_short_2x": ("#ee7fac", "solid")}
BENCH_NAMES = {"^SP500TR": "S&P 500 (tính cả cổ tức)", "BTCUSDT": "BTC"}
SIGNAL_NAMES = {"score": "Điểm tổng", "momentum": "Đà tăng", "quality": "Chất lượng", "value": "Định giá",
                "ma_ratio": "Cách trung bình 200 ngày"}
SIGNALS = {"stocks": ["score", "momentum", "quality", "value"], "crypto": ["score", "ma_ratio"]}
PERCENT = ["total_return", "cagr", "volatility", "max_drawdown", "tracking_error", "turnover", "cost_per_year"]
LABELS = {"method": "Cách", "final_usd": "Vốn cuối (USD)", "total_return": "Tổng lãi", "cagr": "CAGR",
          "volatility": "Biến động", "sharpe": "Sharpe", "sortino": "Sortino", "calmar": "Calmar",
          "max_drawdown": "Max drawdown", "information_ratio": "IR", "tracking_error": "Tracking error",
          "turnover": "Turnover/năm", "cost_usd": "Chi phí (USD)", "cost_per_year": "Chi phí/năm"}
GLOSSARY = {
    "CAGR": "lãi kép trung bình mỗi năm.",
    "Sharpe": "lãi vượt lãi suất phi rủi ro chia cho độ dao động; càng cao càng tốt.",
    "Sortino": "như Sharpe nhưng chỉ phạt dao động phía lỗ.",
    "Max drawdown": "mức giảm sâu nhất từ đỉnh xuống đáy. Calmar = CAGR chia cho mức này.",
    "IR, tracking error": "tracking error là độ lệch so với mốc; IR là lãi hơn mốc chia cho độ lệch đó.",
    "Turnover": "phần danh mục được mua bán trong một năm.",
    "IC, rank IC": "tương quan giữa điểm và lợi nhuận kỳ sau (rank: theo thứ hạng). 0 = điểm không dự báo được gì.",
    "t-stat": "độ chắc chắn so với ngẫu nhiên; trị tuyệt đối dưới 2 là chưa đáng tin.",
    "Block bootstrap": "lấy mẫu lại từng đoạn ngày liền nhau để ước lượng khoảng tin cậy 95%.",
    "Deflated Sharpe": "xác suất Sharpe thật lớn hơn 0 sau khi trừ hao do đã thử nhiều phương án.",
    "PBO": "xác suất overfit: phương án tốt nhất trong mẫu lại thuộc nửa kém khi ra ngoài mẫu.",
    "Alpha, factor": "factor là các nguồn lãi phổ biến (thị trường, cổ phiếu nhỏ, giá rẻ, sinh lời, đầu tư ít, đà "
                     "tăng); alpha là phần lãi còn lại mà factor không giải thích.",
    "VaR, CVaR": "VaR 95%: mức lỗ một ngày chỉ bị vượt 5% số ngày. CVaR: lỗ trung bình của những ngày xấu đó.",
    "Beta": "danh mục thường đi bao nhiêu khi mốc đi 1%.",
    "Funding": "phí trao đổi định kỳ giữa bên long và short của futures vĩnh cửu.",
    "Thanh lý": "sàn đóng vị thế khi ký quỹ không còn đủ; mất gần hết số tiền ký quỹ.",
}


def glossary(*terms):
    items = "".join(f"<dt>{t}</dt><dd>{GLOSSARY[t]}</dd>" for t in terms)
    return f"<details><summary><b>Giải thích thuật ngữ</b></summary><dl>{items}</dl></details>"


def html_table(df, percent=(), digits=2):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            fmt = (lambda v: f"{v:.1%}") if c in percent else (lambda v, d=digits: f"{v:,.{d}f}")
            out[c] = out[c].map(lambda v: "–" if pd.isna(v) else fmt(v))
    return f'<div class="wide">{out.to_html(index=False, border=0)}</div>'


def page(title, body, path, plots=False):
    script = style.plotly(path.parent) if plots else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    english.save(path, style.document(title, body, path.name, head=script))
    return path


def chart(series, title, names=NAMES, percent=False, log=False):
    fig = go.Figure()
    for key, s in series.items():
        color, dash = STYLE[key]
        fig.add_scatter(x=s.index, y=s.to_numpy(), name=names[key], line={"color": color, "width": 2, "dash": dash})
    fig.update_layout(title=title, template="plotly_white", hovermode="x unified", height=400,
                      margin={"l": 50, "r": 20, "t": 50, "b": 30}, legend={"orientation": "h"}, separators=",.")
    if percent:
        fig.update_yaxes(tickformat=".0%")
    if log:
        fig.update_yaxes(type="log")
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})


def conclusion(table):
    """Câu kết thẳng cho kịch bản gốc và chi phí gấp đôi."""
    lines = []
    for scenario in ("base", "cost2x"):
        t = table[table["scenario"] == scenario].set_index("method")
        bench = t.loc["benchmark"]
        for method in METHODS:
            row = t.loc[method]
            more = "hơn" if row["cagr"] > bench["cagr"] else "KHÔNG hơn"
            risk = "hơn" if row["sharpe"] > bench["sharpe"] else "KHÔNG hơn"
            lines.append(f"<li>{SCENARIOS[scenario]}, {NAMES[method]}: CAGR {more} mốc ({row['cagr']:.1%} so "
                         f"{bench['cagr']:.1%}); Sharpe {risk} mốc ({row['sharpe']:.2f} so {bench['sharpe']:.2f}).</li>")
    mine = table[table["method"].isin(METHODS) & table["scenario"].isin(["base", "cost2x"])]
    bench = table[table["method"] == "benchmark"].set_index("scenario")
    wins = sum(r.sharpe > bench.at[r.scenario, "sharpe"] for r in mine.itertuples())
    lead = ("Công thức gốc THUA mốc theo Sharpe ở cả ba cách chia vốn, kể cả khi phí gấp đôi." if wins == 0 else
            f"Công thức gốc hơn mốc theo Sharpe ở {wins}/{len(mine)} trường hợp; chưa phải bằng chứng là hơn.")
    out = (f"<div class='verdict'><b>{lead}</b></div><details><summary>Từng trường hợp</summary><ul>"
           + "".join(lines) + "</ul></details>")
    t = table[table["scenario"] == "base"].set_index("method")
    if "all_members" in t.index:
        all_, bench, picked = t.loc["all_members", "cagr"], t.loc["benchmark", "cagr"], t.loc[list(METHODS), "cagr"]
        out += (f"<p>Tách phần thua: chia đều mọi thành viên đạt {all_:.1%}/năm (mốc theo vốn hóa {bench:.1%}). "
                f"Chênh {all_ - bench:+.1%} là do không theo vốn hóa; chênh giữa bình quân ba cách chọn mã và tham "
                f"chiếu, {picked.mean() - all_:+.1%}, là do chọn mã.</p>")
    return out


def statistics_section(market, result, experiments):
    table, overfit, n_trials = analytics.statistics(market, result, experiments)
    table = table.assign(method=table["method"].map(NAMES)).rename(columns={
        "method": "Cách", "sharpe_raw": "Sharpe (chưa trừ rf)", "low": "KTC dưới", "high": "KTC trên",
        "diff": "Chênh Sharpe so mốc", "diff_low": "Chênh: dưới", "diff_high": "Chênh: trên",
        "dsr": "Deflated Sharpe"})
    return (f"<h3>Độ tin cậy</h3><p class='note'>Khoảng tin cậy (KTC) 95% bằng block bootstrap. Số lần thử đã ghi "
            f"cho riêng thị trường này trong experiments.csv: {n_trials}. PBO giữa ba cách: {overfit['pbo']:.2f} (chỉ ba phương án gần giống "
            "nhau nên con số này yếu).</p>" + html_table(table))


def decomposition_section(result):
    table, by_symbol, by_sector = analytics.decomposition(result)
    table = table.assign(method=table["method"].map(NAMES)).rename(columns={
        "method": "Đường", "alpha_year": "Alpha/năm", "t_alpha": "t của alpha", "r2": "R²", "mkt_rf": "Thị trường",
        "smb": "Cổ nhỏ", "hml": "Giá rẻ", "rmw": "Sinh lời", "cma": "Đầu tư ít", "mom": "Đà tăng"})
    top = pd.concat([by_symbol.head(10), by_symbol.tail(10)]).rename_axis("Mã").rename("Lãi lỗ (USD)").reset_index()
    sector = by_sector.rename_axis("Ngành").rename("Lãi lỗ (USD)").reset_index()
    return ("<h3>Phân rã theo Fama-French 5 factor và momentum</h3><p class='note'>Hồi quy lợi suất ngày, sai số "
            "chuẩn Newey-West.</p>" + html_table(table, ["Alpha/năm"]) +
            "<h3>Đóng góp theo ngành (chia đều)</h3>" + html_table(sector) +
            "<h3>10 mã lãi nhất và 10 mã lỗ nhất (chia đều)</h3>" + html_table(top))


def capacity_section(rows, benchmark_cagr):
    df = pd.DataFrame(rows).drop(columns="market")
    df.columns = ["Vốn (USD)", "CAGR", "Chi phí/năm", "Lệnh khớp một phần", "Tỷ lệ đã đầu tư"]
    edge = df["CAGR"].iloc[0] - benchmark_cagr
    note = ("Ngay ở vốn nhỏ nhất chiến lược đã không hơn mốc, nên không có lợi thế nào để chi phí ăn mất; bảng chỉ "
            "cho thấy lãi giảm thế nào khi vốn tăng." if edge <= 0 else
            f"Lợi thế so mốc ở vốn nhỏ: {edge:.1%}/năm; hết khi CAGR xuống dưới {benchmark_cagr:.1%}.")
    if df["CAGR"].iloc[1:].max() > df["CAGR"].iloc[0]:
        note += (" CAGR ở vốn lớn cao hơn vốn nhỏ KHÔNG phải vì vốn lớn lợi hơn: lệnh không khớp hết nên nhiều tiền "
                 "nằm yên (xem cột tỷ lệ đã đầu tư), thành một danh mục khác.")
    return (f"<h3>Sức chứa vốn (chia đều)</h3><p class='note'>{note} Trần mỗi lệnh 5% khối lượng ngày.</p>" +
            html_table(df, ["CAGR", "Chi phí/năm", "Lệnh khớp một phần", "Tỷ lệ đã đầu tư"]))


def futures_section(study):
    head = "<h3>Futures USDT-M so với spot</h3>"
    if study is None:
        return head + "<p class='warn'>Chưa có dữ liệu futures/funding.</p>"
    table, curves = study
    t = table.assign(variant=table["variant"].map(VARIANTS), scenario=table["scenario"].map(SCENARIOS))
    t = t.rename(columns={**LABELS, "variant": "Phương án", "scenario": "Kịch bản", "funding_usd":
                          "Funding trả (USD)", "liquidations": "Số lần thanh lý"})
    first = min(s.index.min() for s in curves.values())
    return (head + f"<p class='note'>Giai đoạn riêng, từ {first:%m/%Y} (khi có dữ liệu futures), ngắn hơn bảng spot "
            "phía trên nên số của BTC khác. Mọi dòng trong mục này cùng giai đoạn. Ký quỹ cô lập, tổng danh nghĩa 1x không quá vốn, short tối đa "
            "50%. Funding tính thật (theo giá open ngày), thanh lý theo giá cao/thấp trong ngày.</p>" +
            html_table(t, [LABELS[c] for c in PERCENT]) +
            chart(curves, "Đường vốn (USD, thang log)", VARIANTS, log=True) +
            perp_section(analytics.stock_perps()))


def perp_section(perps):
    head = "<h3>Stock perpetual Binance: funding và độ lệch giá</h3>"
    if perps is None:
        return head + "<p class='warn'>Chưa có dữ liệu stock perpetual.</p>"
    t = perps["table"].sort_values("stock")
    summary = (f"<ul><li>{len(t)} hợp đồng, dữ liệu {perps['start']:%d/%m/%Y} đến {perps['end']:%d/%m/%Y}; trung "
               f"vị {t['days'].median():.0f} ngày so được mỗi hợp đồng.</li>"
               f"<li>Funding quy ra năm: trung bình {t['funding_per_year'].mean():+.1%}, trung vị "
               f"{t['funding_per_year'].median():+.1%} (dương là bên long trả bên short).</li>"
               f"<li>Giá hợp đồng so với giá cổ phiếu: lệch trung bình {t['mean_gap'].mean():+.2%}, độ lớn lệch trung "
               f"bình {t['mean_abs_gap'].mean():.2%}, lần lệch lớn nhất {t['max_abs_gap'].max():.1%}.</li></ul>")
    named = t.rename(columns={"perp": "Hợp đồng", "stock": "Cổ phiếu", "days": "Số ngày", "funding_per_year":
                              "Funding/năm", "mean_gap": "Lệch TB", "mean_abs_gap": "Độ lớn lệch TB",
                              "max_abs_gap": "Lệch lớn nhất"})
    table = html_table(named, ["Funding/năm", "Lệch TB", "Độ lớn lệch TB", "Lệch lớn nhất"])
    return (head + "<p class='warn'>Số liệu thị trường, không phải hiệu suất chiến lược. Lịch sử ngắn (chưa đầy một "
            "năm, nằm trong đoạn để riêng) nên không kết luận gì về lãi lỗ. Giá hợp đồng đóng ngày theo giờ UTC, "
            "cổ phiếu đóng lúc 16:00 New York, nên một phần độ lệch là do lệch giờ; chỉ so ngày sàn cổ phiếu mở."
            "</p>" + summary + f"<details><summary>Từng hợp đồng</summary>{table}</details>")


def backtest_section(market, result, extra):
    table, runs = result["table"], result["runs"]
    body = [f"<h2>{MARKETS[market]}</h2><p class='note'>{result['start']:%d/%m/%Y} đến {result['end']:%d/%m/%Y}; "
            f"mốc {BENCH_NAMES.get(result['benchmark'], result['benchmark'])}, cùng quy ước khớp lệnh và phí.</p>"]
    suspicious = table[(table["method"] != "benchmark") & (table["sharpe"] > 2)]
    if len(suspicious):
        body.append("<p class='warn'>Sharpe trên 2: đẹp bất thường, phải kiểm lỗi trước khi tin.</p>")
    body.append("<h3>Kết luận</h3>" + conclusion(table))
    for scenario, label in SCENARIOS.items():
        t = table[table["scenario"] == scenario].drop(columns="scenario")
        t = t.assign(method=t["method"].map(NAMES)).rename(columns=LABELS)
        if market == "crypto" and scenario == "haircut30":
            label = "Coin hết giá mất thêm 30%"
        body.append(f"<h3>{label}</h3>" + html_table(t, [LABELS[c] for c in PERCENT]))
    same = table.set_index(["method", "scenario"])["final_usd"]
    if same.get(("equal", "base")) == same.get(("inverse_vol", "base")):
        body.append("<p class='note'>\"Chia đều\" và \"Nghịch đảo biến động\" ra cùng một số: số mã nhân trần mỗi mã "
                    "vừa đúng 100% vốn, nên mã nào cũng chạm trần và hai cách thành một.</p>")
    shown = [m for m in NAMES if (m, "base") in runs]
    equity = {m: runs[(m, "base")].equity.set_index("date")["equity"] for m in shown}
    body.append(chart(equity, "Đường vốn (USD, thang log, chi phí gốc)", log=True))
    body.append(chart({m: drawdown(s) for m, s in equity.items()}, "Drawdown", percent=True))
    body += extra
    v = result["violations"]
    if len(v):
        v = v.assign(method=v["method"].map(NAMES).fillna(v["method"]))
        count = v.groupby(["method", "level"]).size().rename("số dòng").reset_index()
        body.append("<h3>Cảnh báo khi xây danh mục</h3>" + html_table(count.rename(columns={"method": "Cách", "level": "Mức"})) +
                    html_table(v.tail(10)[["method", "signal_date", "level", "message"]].rename(
                        columns={"method": "Cách", "signal_date": "Ngày", "level": "Mức", "message": "Ghi chú"})))
    return "".join(body)


FEATURE_NAMES = {"mom_12_1": "Đà tăng 12 tháng", "mom_6": "Đà tăng 6 tháng", "vol": "Biến động năm",
                 "ep": "Lợi nhuận/giá"}


def _exposure_table(profile):
    rows = []
    for method, p in profile["methods"].items():
        e = p["exposures"]
        features = {FEATURE_NAMES.get(k, k): float(v) for k, v in e.get("features", {}).items()}
        row = {"Cách": NAMES[method], "Số mã": len(p["weights"]), "Đã đầu tư": e["invested"], "Beta": e.get("beta"),
               **features,
               "VaR 95% (1 ngày)": p["var"], "CVaR 95%": p["cvar"], "VaR lịch sử chiến lược": p["strategy_var"][0],
               "CVaR lịch sử chiến lược": p["strategy_var"][1], "Cú sốc giá": p["shock"]}
        rows.append(row)
    percent = ["Đã đầu tư", "VaR 95% (1 ngày)", "CVaR 95%", "VaR lịch sử chiến lược", "CVaR lịch sử chiến lược",
               "Cú sốc giá", *FEATURE_NAMES.values()]
    table = pd.DataFrame(rows).rename(columns={"log_market_cap": "Quy mô (log vốn hóa)"})
    return html_table(table, percent)


def risk_section(market, profile):
    body = [f"<h2>{MARKETS[market]}</h2><p class='note'>Danh mục đích tại {profile['asof']:%d/%m/%Y} (mới nhất "
            "trước giai đoạn kiểm cuối). Các cột đặc trưng là trung bình theo tỷ trọng.</p><h3>Phơi nhiễm, VaR, CVaR, cú sốc giá</h3>", _exposure_table(profile)]
    for method, p in profile["methods"].items():
        body.append(f"<h3>{NAMES[method]}</h3>")
        if p["violations"]:
            body.append("<p class='warn'>Vi phạm giới hạn: " + "; ".join(map(str, p["violations"])) + "</p>")
        else:
            body.append("<p>Không vi phạm giới hạn.</p>")
        w = p["weights"].sort_values(ascending=False).rename_axis("Mã").rename("Tỷ trọng").reset_index()
        body.append(html_table(w, ["Tỷ trọng"]))
        if "sector" in p["exposures"] and market == "stocks":
            sector = p["exposures"]["sector"].rename_axis("Ngành").rename("Tỷ trọng").reset_index()
            body.append(html_table(sector, ["Tỷ trọng"]))
        columns = {"period": "Giai đoạn", "return": "Lợi nhuận", "max_drawdown": "Max drawdown",
                   "uncovered_weight": "Tỷ trọng không phủ được", "uncovered": "Mã thiếu"}
        percent = ["Lợi nhuận", "Max drawdown", "Tỷ trọng không phủ được"]
        body.append("<p>Danh mục hiện tại đi qua các đợt giảm cũ (mua và giữ):</p>" +
                    html_table(p["stress"].rename(columns=columns), percent))
        if len(p["history_stress"]):
            body.append("<p>Chiến lược thực tế trong các đợt đó (backtest):</p>" +
                        html_table(p["history_stress"].rename(columns=columns), percent))
    return "".join(body)


def risk_summary(market, profile):
    """Một câu: danh mục này mất bao nhiêu trong đợt giảm cũ nặng nhất (số lấy từ bảng bên dưới)."""
    worst = []
    for p in profile["methods"].values():
        stress = p["stress"]
        if len(stress):
            worst.append((float(stress["max_drawdown"].max()), float(stress["uncovered_weight"].max())))
    if not worst:
        return ""
    low, high = min(w for w, _ in worst), max(w for w, _ in worst)
    missing = " Một số mã chưa niêm yết ở các đợt đó nên con số thiếu phần này." if max(u for _, u in worst) > 0 else ""
    span = f"{high:.0%}" if f"{low:.0%}" == f"{high:.0%}" else f"{low:.0%} đến {high:.0%}"
    return (f"<div class='verdict'><b>{MARKETS[market]}:</b> nếu giữ nguyên qua đợt giảm cũ nặng nhất, các danh mục "
            f"dưới đây từng mất {span} tính từ đỉnh.{missing}</div>")


RISK_INTRO = ("<p class='warn'><b>Đây KHÔNG phải danh mục đang theo dõi.</b> Trang này đo rủi ro của danh mục theo "
              "<b>công thức gốc</b> (phương án không được chọn) tại ngày tín hiệu cuối trước giai đoạn kiểm cuối. Mã "
              "đang giữ giả lập xem ở trang <a href='watchlist.html'>Theo dõi</a>.</p>")


def run_backtests(markets=MARKETS, out=OUT, experiments=None):
    experiments = experiments or ROOT / "experiments.csv"
    results, errors = backtest_all(list(markets))
    capacity = pmap(run_capacity, [(m, c, results[m]["weights"]["equal"]) for m in results for c in CAPITALS]) \
        if results else []
    sections, risk_sections, summaries = [], [], []
    for market in markets:
        if market in errors:
            sections.append(f"<h2>{MARKETS[market]}</h2><p class='warn'>Chưa chạy được: {errors[market]}</p>")
            continue
        result = results[market]
        t = result["table"].set_index(["method", "scenario"])
        extra = [statistics_section(market, result, experiments)]
        if market == "stocks":
            extra.append(decomposition_section(result))
        extra.append(capacity_section([r for r in capacity if r["market"] == market],
                                      t.loc[("benchmark", "base"), "cagr"]))
        if market == "crypto":
            result["futures"] = futures_study(result)
            extra.append(futures_section(result["futures"]))
        sections.append(backtest_section(market, result, extra))
        result["profile"] = analytics.risk_profile(market, result, load(market))
        risk_sections.append(risk_section(market, result["profile"]))
        summaries.append(risk_summary(market, result["profile"]))
    intro = ("<p class='note'>Kết quả mô phỏng trên dữ liệu trước giai đoạn kiểm cuối, không phải khuyến nghị mua bán. "
             "Tín hiệu ở close, khớp open phiên sau. Xem data_quality.md về thiên lệch sống sót (mã đã rời sàn "
             "không lấy được giá làm kết quả đẹp hơn thực tế).</p>")
    path = page("Công thức gốc trên quá khứ", intro + glossary(
        "CAGR", "Sharpe", "Sortino", "Max drawdown", "IR, tracking error", "Turnover", "Block bootstrap",
        "Deflated Sharpe", "PBO", "Alpha, factor", "Funding", "Thanh lý") + "".join(sections),
        Path(out) / "backtest.html", bool(results))
    page("Rủi ro của công thức gốc", RISK_INTRO + "".join(summaries)
         + glossary("VaR, CVaR", "Beta", "Max drawdown") + ("".join(risk_sections) or
         "<p class='warn'>Chưa có kết quả.</p>"), Path(out) / "risk.html")
    return path, results


def research_section(market):
    """Trả (html, bảng IC). Chạy được trong tiến trình con."""
    missing = [t for t in TABLES[market] if not io.table_path(t).exists()]
    if missing:
        return f"<h2>{MARKETS[market]}</h2><p class='warn'>Chưa chạy được: thiếu bảng {missing}</p>", None
    data = load(market)
    bundle = cached_features(market, data)
    scores, log = bundle["scores"], bundle["log"]
    if scores.empty:
        return f"<h2>{MARKETS[market]}</h2><p class='warn'>Chưa chạy được: không có điểm nào</p>", None
    columns = SIGNALS[market]
    vi = SIGNAL_NAMES
    body = [f"<h2>{MARKETS[market]}</h2><p class='note'>Điểm hàng tháng, {scores['signal_date'].nunique()} kỳ, "
            f"{scores['signal_date'].min():%m/%Y} đến {scores['signal_date'].max():%m/%Y}. t-stat hiệu chỉnh "
            "Newey-West.</p>"]
    summary = ic_summary(scores, data["prices"], columns)
    big = summary[summary["rank_ic"].abs() > 0.1]
    if (big["t_rank_ic"].abs() >= 2).any():
        body.append("<p class='warn'>Có rank IC trị tuyệt đối trên 0,1 và t từ 2: bất thường, phải kiểm lỗi trước khi tin.</p>")
    elif len(big):
        body.append(f"<p class='note'>Rank IC lớn nhất tới {summary['rank_ic'].abs().max():.2f} nhưng đây là nhiễu, không phải tín hiệu mạnh: "
                    f"mỗi kỳ chỉ xếp hạng khoảng {summary['names'].mean():.0f} mã và t đều dưới 2.</p>")
    named = summary.assign(signal=summary["signal"].replace(vi)).rename(columns={"signal": "Tín hiệu", "months": "Số tháng nắm", "periods": "Số kỳ", "ic": "IC",
                                    "rank_ic": "Rank IC", "t_ic": "t của IC", "t_rank_ic": "t của rank IC",
                                    "names": "Số mã TB"})
    strong = summary[summary["t_rank_ic"].abs() >= 2]
    body.append("<div class='verdict'><b>" + (
        "Không tín hiệu nào dự báo được lợi nhuận một cách đáng tin" if strong.empty else
        f"{strong['signal'].nunique()} tín hiệu có |t| từ 2 trở lên, cần xem dấu và độ lớn") +
        "</b> (rank IC quanh 0; |t| dưới 2 là chưa phân biệt được với ngẫu nhiên).</div>")
    named["Số mã TB"] = named["Số mã TB"].round().astype(int)
    for c in ("t của IC", "t của rank IC"):
        named[c] = named[c].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    body.append("<h3>IC theo tín hiệu và số tháng nắm giữ</h3>" + html_table(named, digits=3))
    fwd = forward_returns(data["prices"], scores["signal_date"].unique(), 1)
    rows = []
    for column in columns:
        groups, stats = quantiles(scores, fwd, column)
        rows.append({"Tín hiệu": vi.get(column, column), **{f"nhóm {int(k)}": v for k, v in groups.items()},
                     "Chênh nhóm 5 - 1": stats["spread"], "t của chênh": stats["t_spread"],
                     "Turnover nhóm 5": stats["turnover"], "Số kỳ": stats["periods"]})
    percent = [f"nhóm {i}" for i in range(1, 6)] + ["Chênh nhóm 5 - 1", "Turnover nhóm 5"]
    body.append("<h3>Lợi nhuận tháng sau theo 5 nhóm điểm (5 = cao nhất)</h3>" +
                html_table(pd.DataFrame(rows), percent))
    corr = signal_correlation(scores, columns).rename(index=vi, columns=vi).rename_axis("Tín hiệu").reset_index()
    body.append("<h3>Tương quan giữa các tín hiệu</h3>" + html_table(corr))
    if market == "stocks" and len(log):
        log = log.sort_values("signal_date").tail(10)
        log = log.assign(signal_date=pd.to_datetime(log["signal_date"]).dt.strftime("%m/%Y"), message=log["message"].str.replace(
            r"'(momentum|quality|value)'", lambda m: SIGNAL_NAMES[m[1]].lower(), regex=True).str.replace(
            r"[{}]", "", regex=True)).rename(columns={"signal_date": "Ngày", "message": "Ghi chú"})
        body.append("<h3>Mã bị loại (10 dòng gần nhất)</h3>" + html_table(log))
    return "".join(body), summary


def run_research(markets=MARKETS, out=OUT):
    done = pmap(research_section, [(m,) for m in markets])
    summaries = {m: s for m, (_, s) in zip(markets, done) if s is not None}
    body = glossary("IC, rank IC", "t-stat", "Turnover") + "".join(html for html, _ in done)
    return page("Từng tín hiệu dự báo được bao nhiêu", body, Path(out) / "research.html"), summaries
