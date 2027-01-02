"""report/phan_bo.html "Mua gì": một mạch từ thị trường, lọc mã, phân tích từng mã, chia vốn, thử rủi ro tới danh mục cuối.

Chỉ dùng những phần đã đạt ở phép thử (report/phuong_phap.html): lõi 50 công ty lớn nhất và dự báo biến động HAR.
"""
import json
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data import io
from data.config import ROOT, data_dir, load_config
from lab.bien_dong import outlook
from portfolio import core, har
from report import charts, english, invest, style
from risk.covariance import covariance, daily_returns
from risk.exposures import betas
from risk.stress import period_stress, portfolio_returns, var_cvar

OUT = ROOT / "report" / "phan_bo.html"
SECTORS = {"Information Technology": "Công nghệ", "Communication Services": "Truyền thông, internet",
           "Consumer Discretionary": "Tiêu dùng không thiết yếu", "Consumer Staples": "Tiêu dùng thiết yếu",
           "Health Care": "Y tế, dược", "Financials": "Tài chính", "Industrials": "Công nghiệp", "Energy": "Năng lượng",
           "Materials": "Vật liệu", "Utilities": "Điện, nước", "Real Estate": "Bất động sản"}
GATES = {"g_profit": "có lãi 4 quý gần nhất", "g_growth": "doanh thu tăng trên 10%, năm trước cũng tăng",
         "g_quality": "biên lợi nhuận rộng ra, dòng tiền dương", "g_price": "P/E dưới 40",
         "g_trend": "giá trên trung bình 200 ngày", "g_risk": "không có cờ rủi ro"}
MEANS = (0.04, 0.08, 0.10)  # lãi trung bình mỗi năm: GIẢ ĐỊNH, không phải dự báo; số giữa dùng cho khoảng tiền
CONCENTRATED = 0.30  # như trần ngành trong config/risk.yaml; ở đây chỉ để cảnh báo


def next_quarter(last):
    return (pd.Timestamp(last) + pd.Timedelta(days=1) + pd.offsets.QuarterEnd(0)).normalize()


def v2(name, start=None, end=None, symbols=None):
    """Bảng stocks_v2 (giá từ 2005, vốn hóa). Chỉ dùng để đo rủi ro và vốn hóa hôm nay, không tính hiệu suất."""
    rules = [("date", ">=", pd.Timestamp(start))] if start else []
    rules += [("date", "<=", pd.Timestamp(end))] if end else []
    rules += [("symbol", "in", symbols)] if symbols else []
    return pd.read_parquet(data_dir() / "processed" / "stocks_v2" / f"{name}.parquet", filters=rules or None)


def crash_2008(weights):
    """Danh mục hôm nay qua 09/10/2007-09/03/2009. Mã chưa niêm yết lúc đó được cho đi theo S&P 500, không coi là tiền mặt."""
    start, end = "2007-10-09", "2009-03-09"
    prices = v2("prices", start, end, list(weights.index)).pivot(
        index="date", columns="symbol", values="adj_close")
    bench = v2("benchmark", start, end).set_index("date")["adj_close"]
    have = [s for s in weights.index if s in prices and pd.notna(prices[s].iloc[0])]
    path = (prices[have].ffill() / prices[have].iloc[0] * weights[have]).sum(axis=1)
    path += bench.reindex(path.index).ffill() / bench.iloc[0] * (1 - weights[have].sum())
    gone = weights.index.difference(have)
    return {"period": "2007-2009", "return": float(path.iloc[-1] - 1), "max_drawdown": float((1 - path / path.cummax()).max()),
            "uncovered_weight": float(weights[gone].sum()), "uncovered": ", ".join(gone) + " (cho đi theo S&P 500)"}


def fill_caps(table, last):
    """Mã thiếu vốn hóa mới thì dùng số gần nhất, chỉnh theo giá từ đó tới nay. Trả (vốn hóa, các mã đã dùng số cũ)."""
    caps, missing = table["cap"].copy(), table.index[table["cap"].isna()]
    if not len(missing):
        return caps, []
    old = v2("mcap", symbols=list(missing)).dropna(subset=["market_cap"])
    old = old[old["date"] > last - pd.DateOffset(years=2)].sort_values("date").groupby("symbol").tail(1)
    prices = io.load_prices("stocks", symbols=list(missing), include_holdout=True).pivot(index="date", columns="symbol", values="close")
    used = []
    for r in old.itertuples():
        then = prices[r.symbol].loc[:r.date].dropna() if r.symbol in prices else []
        if len(then):
            caps[r.symbol] = r.market_cap * prices[r.symbol].dropna().iloc[-1] / then.iloc[-1]
            used.append(r.symbol)
    return caps, used


def compute():
    """Mọi con số của trang, chưa có HTML."""
    table, last = invest.screen()
    table = table.set_index("s")
    issuers = io.load_issuers().drop_duplicates("symbol").set_index("symbol")["issuer"].to_dict()
    caps, stale = fill_caps(table, last)
    weights = core.weights(core.one_per_company(caps, issuers)).sort_values(ascending=False)
    names = list(weights.index)
    prices = io.load_prices("stocks", include_holdout=True)
    held = prices[prices["symbol"].isin(names)]
    returns = daily_returns(held)
    bench = io.read_table("stocks_benchmark", include_holdout=True).set_index("date")["adj_close"].sort_index()
    adj = held.pivot(index="date", columns="symbol", values="adj_close")
    # biến động tháng tới từng mã (HAR); mã quá ít lịch sử thì dùng 252 phiên
    vol = pd.Series({s: har.forecast(adj[s].dropna(), [last]).iloc[0] for s in names}).fillna(table["vol"])
    cov = covariance(returns, last, names, 252, 126) * 252
    if missing := [s for s in names if s not in cov.index]:
        raise ValueError(f"thiếu lịch sử giá để tính rủi ro: {missing}")
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    ahead = corr * np.outer(vol[cov.index], vol[cov.index])
    w = weights[cov.index]
    total = float(np.sqrt(w @ ahead @ w))
    risk = load_config("risk")
    past, _ = portfolio_returns(weights, returns, last, 252)
    # dự báo thẳng trên chuỗi lãi của danh mục, cùng cách với S&P 500, để hai con số so được với nhau
    path_, _ = portfolio_returns(weights, returns, last, 1250)
    whole = float(har.forecast((1 + path_).cumprod(), [last]).iloc[0])
    have = returns[names].notna().mul(weights, axis=1).sum(axis=1)
    whole_path = (returns[names].fillna(0).mul(weights, axis=1).sum(axis=1) / have.where(have > 0.5)).dropna()
    recent = adj.ffill().iloc[-504:]
    beta = betas(returns, bench.pct_change(), last, names, 252, 126)
    return {"table": table, "last": last, "weights": weights, "vol": vol, "beta": beta, "total_vol": whole,
            "share": (w * (ahead @ w) / total ** 2).sort_values(ascending=False),
            "var": var_cvar(past, risk["var"]["level"]),
            "stress": pd.concat([pd.DataFrame([crash_2008(weights)]), period_stress(weights, held, risk["stress"]["periods"], last)], ignore_index=True),
            "bench": bench, "stale": stale, "ahead": {m: outlook(whole_path, last, m).loc["12 tháng"] for m in MEANS},
            "path": {"price": recent.iloc[::-5].iloc[::-1], "ma": adj.ffill().rolling(200, min_periods=150).mean().reindex(recent.index).iloc[::-5].iloc[::-1]}, "no_cap": list(caps.index[caps.isna()]),
            "market": {"vol": float(har.forecast(bench, [last]).iloc[0]), "usual": float(bench.pct_change().std() * 252 ** 0.5),
                       "ma": float(bench.iloc[-1] / bench.tail(200).mean() - 1),
                       "high": float(bench.iloc[-1] / bench.tail(252).max() - 1),
                       "breadth": float((table["ma"] > 0).mean()), "beta": float((w * beta[w.index]).sum())}}


def evidence():
    path = ROOT / "report" / "methods_N7.csv"
    curves = ROOT / "report" / "methods_N7_curves.csv"
    if not path.exists() or not curves.exists():
        return None, None
    return pd.read_csv(path), pd.read_csv(curves, index_col=0, parse_dates=True)


def log(d, path=None):
    """Ghi danh mục đề xuất của ngày dữ liệu này, để sau này chấm bằng giá thật. Cùng ngày thì ghi đè."""
    path = path or data_dir() / "processed" / "decision" / "log.csv"
    new = pd.DataFrame({"date": f"{d['last']:%Y-%m-%d}", "symbol": d["weights"].index, "weight": d["weights"].round(6).to_numpy(),
                        "close": d["table"]["close"][d["weights"].index].to_numpy()})
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["date"] != new["date"].iloc[0]], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def pct(v, sign=False, digits=1):
    return "—" if v is None or pd.isna(v) else f"{v:{'+' if sign else ''}.{digits}%}"


def tile(label, value, note=""):
    return f"<div class='tile'><span>{label}</span><b>{value}</b><small>{note}</small></div>"


def step(number, title, body, out):
    return (f"<section class='step' id='b{number}'><h2><span class='num'>{number}</span>{title}</h2>{body}"
            f"<p class='out'><b>Rút ra:</b> {out}</p></section>")


def bars(rows, digits=1):
    """Thanh ngang: (tên, giá trị 0..1). Nhãn số luôn hiện nên không phụ thuộc màu."""
    top = max(v for _, v in rows)
    return "<div class='bars'>" + "".join(
        f"<div><span>{escape(n)}</span><i><u style='width:{v / top:.1%}'></u></i><b>{pct(v, digits=digits)}</b></div>" for n, v in rows) + "</div>"


def reasons(row):
    """(số phép kiểm đạt, số phép kiểm đo được, chữ điểm yếu). Thiếu số liệu thì nói là chưa đo được, không tính là xấu."""
    weak, unknown = [], []
    known = pd.Series(True, invest.GATES)
    if pd.isna(row["ep"]):
        known["g_profit"] = False
        unknown.append("lợi nhuận")
    elif row["ep"] <= 0:
        weak.append("đang lỗ")
    if pd.isna(row["growth"]) or pd.isna(row["growth_before"]):
        known["g_growth"] = False
        unknown.append("tăng trưởng")
    elif row["growth"] <= invest.MIN_GROWTH:
        weak.append(f"doanh thu {'tăng' if row['growth'] >= 0 else 'giảm'} {pct(abs(row['growth']), digits=0)}")
    elif row["growth_before"] <= 0:
        weak.append("doanh thu năm trước đó giảm")
    # ngân hàng, bảo hiểm không có biên lợi nhuận hoạt động và dòng tiền theo nghĩa thường
    if pd.isna(row["margin_up"]) or pd.isna(row["fcf"]):
        known["g_quality"] = False
        unknown.append("biên lợi nhuận")
    else:
        weak += ["biên lợi nhuận hẹp lại"] * int(row["margin_up"] <= 0) + ["dòng tiền âm"] * int(row["fcf"] <= 0)
    if pd.isna(row["pe"]):
        known["g_price"] = False  # đang lỗ hoặc thiếu lợi nhuận: P/E không có nghĩa
    elif row["pe"] >= invest.MAX_PE:
        weak.append(f"đắt, P/E {row['pe']:.0f}")
    if pd.isna(row["ma"]):
        known["g_trend"] = False
        unknown.append("xu hướng")
    elif row["ma"] <= 0:
        weak.append("giá dưới trung bình 200 ngày")
    weak += [f for f in row["flags"] if f not in ("lợi nhuận âm", "số liệu lạ")]
    if "số liệu lạ" in row["flags"]:
        weak.append("doanh thu một quý nhảy bất thường, cần xem báo cáo gốc")
    text = "; ".join(weak + (["chưa đo được: " + ", ".join(unknown)] if unknown else []))
    return int(sum(bool(row[g]) for g in invest.GATES if known[g])), int(known.sum()), text


def pick_table(d):
    t, body = d["table"], []
    for i, (s, w) in enumerate(d["weights"].items(), 1):
        r = t.loc[s]
        n, of, weak = reasons(r)
        body.append(f"<tr id='ma-{s}'{' class=more hidden' if i > 10 else ''}><td><button type='button' class='open' aria-expanded='false' data-s='{s}'>{s}</button>"
                    f"<small>{SECTORS.get(r['sector'], r['sector'])}</small></td><td class='w'>{pct(w, digits=2)}</td>"
                    f"<td>{10000 * w:,.0f}</td><td>{r['close']:,.2f}</td><td>{pct(d['vol'][s], digits=0)}</td>"
                    f"<td>{n}/{of}</td><td class='l'>{escape(weak) or 'không thấy điểm yếu'}</td></tr>")
    return ("<div class='wide'><table id='plan'><thead><tr><th>Mã (bấm để xem giá)</th><th>Tỷ trọng</th><th>Nếu vốn 10.000</th><th>Giá đóng cửa</th>"
            "<th>Dao động năm (dự báo)</th><th>Số phép kiểm đạt</th><th class='l'>Điểm cần để ý</th></tr></thead><tbody>"
            + "".join(body) + "</tbody></table></div>")


def portfolio_map(d):
    """Ô to = nhiều vốn, đậm = dự báo dao động mạnh."""
    vol = d["vol"][d["weights"].index]
    low, high = vol.min(), vol.max()
    items = [(d["table"].at[s, "sector"], s, w, (vol[s] - low) / (high - low), pct(w),
              f"{s}: {pct(w, digits=2)} vốn, dao động {pct(vol[s], digits=0)}/năm") for s, w in d["weights"].items()]
    return (charts.treemap(items) + f"<p class='key'>Ô to là nhiều vốn; mã cùng ngành nằm cạnh nhau. Dao động {pct(low, digits=0)} <i></i> {pct(high, digits=0)}/năm</p>")


def year_ahead(ahead):
    """ahead: {lãi giả định: dòng 12 tháng của outlook}. Không ghi xác suất lỗ rất sâu: kiểm thử cho thấy cách này không báo trước được 2008."""
    a = ahead[MEANS[1]]
    money = lambda q: f"{10000 * (1 + a[q]):,.0f}"
    return (f"<h3>Bỏ 10.000, sau 12 tháng</h3><div class='tiles'>{tile('Khoảng giữa (50%)', money('q25') + ' đến ' + money('q75'))}"
            f"{tile('Khoảng rộng (90%)', money('q05') + ' đến ' + money('q95'))}</div>"
            + f"<p class='note'>Hai khoảng trên giả định lãi trung bình {MEANS[1]:.0%}/năm. Đổi giả định thì khả năng lỗ đổi theo:</p>"
            "<div class='wide'><table><thead><tr><th>Lãi trung bình giả định</th><th>Khả năng lỗ</th><th>Lỗ quá 10%</th><th>Lỗ quá 20%</th></tr></thead><tbody>"
            + "".join(f"<tr><td>{m:.0%}/năm</td>" + "".join(f"<td>{pct(x[k], digits=0)}</td>" for k in ("lo0", "lo10", "lo20")) + "</tr>" for m, x in ahead.items())
            + "</tbody></table></div><p><b>Cách tính này không lường được đợt sập như 2008.</b> Cuối 10/2007 nó chỉ cho 0,9% khả năng mất quá 30%, rồi thị trường Mỹ mất 38% trong 12 tháng. "
            "Muốn biết sức chịu đựng thì nhìn bảng dưới, đừng nhìn xác suất.</p>")


def funnel(table):
    left, rows = pd.Series(True, table.index), [("Đang trong S&P 500", len(table))]
    for g, good in GATES.items():
        left &= table[g]
        rows.append((good[0].upper() + good[1:], int(left.sum())))
    top = rows[0][1]
    return "<div class='bars funnel'>" + "".join(
        f"<div><span>{escape(n)}</span><i><u style='width:{v / top:.1%}'></u></i><b>{v}</b></div>" for n, v in rows) + "</div>"


def growth_table(d):
    t = d["table"]
    good = t[t["ok"]].sort_values("growth", ascending=False)
    body = "".join(
        f"<tr><td><b>{s}</b><small>{SECTORS.get(r.sector, r.sector)}</small></td><td>{pct(d['weights'].get(s), digits=2) if s in d['weights'] else 'không'}</td>"
        f"<td>{pct(r.growth, True)}</td><td>{pct(r.margin_up, True)}</td><td>{r.pe:.1f}</td><td>{pct(r.ma, True)}</td><td>{pct(r.ret12, True)}</td></tr>"
        for s, r in zip(good.index, good.itertuples()))
    return ("<div class='wide'><table><thead><tr><th>Mã</th><th>Trong danh mục</th><th>Doanh thu 12 tháng</th><th>Biên lợi nhuận đổi</th><th>P/E</th>"
            f"<th>So TB 200 ngày</th><th>Giá 12 tháng qua</th></tr></thead><tbody>{body}</tbody></table></div>"), good.index


def curve_chart(curves):
    fig = go.Figure()
    for key, name, color, dash in (("c", "Danh mục 50 công ty lớn", "#257de0", "solid"), ("sp500", "S&P 500", "#888888", "dash"),
                                   ("a", "Chỉ mua mã tăng trưởng", "#f47230", "solid")):
        e = 10000 * (1 + curves[key]).cumprod()
        e = e.groupby(e.index.to_period("W")).tail(1)
        fig.add_scatter(x=e.index, y=e.round(0), name=name, line={"color": color, "width": 2, "dash": dash}, hovertemplate="%{y:,.0f}")
    fig.update_layout(template="plotly_white", hovermode="x unified", height=360, separators=",.",
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0}, margin={"l": 50, "r": 8, "t": 40, "b": 30})
    fig.update_yaxes(type="log", tickvals=[10000, 20000, 40000, 80000], tickformat=",.0f", fixedrange=True)
    fig.update_xaxes(fixedrange=True)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True, "displayModeBar": False})


def evidence_step(stats, curves):
    if stats is None:
        return "<p class='warn'>Chưa có kết quả phép thử (chạy <code>python -m evaluation.methods N7</code>).</p>", "chưa có bằng chứng."
    s = stats.set_index(["window", "model"])
    names = {"c": "Danh mục 50 công ty lớn (đang dùng)", "d": "70% lớn, 30% mã tăng trưởng", "b": "Mã tăng trưởng, thiếu thì lấp bằng công ty lớn",
             "a": "Chỉ mã tăng trưởng, thiếu thì giữ tiền", "sp500": "S&P 500"}
    rows = "".join(f"<tr><td>{v}</td>" + "".join(f"<td>{pct(s.at[(p, k), 'cagr'])}</td><td>{pct(s.at[(p, k), 'max_drawdown'], digits=0)}</td>"
                                                for p in ("tìm", "kiểm")) + f"<td>{s.at[('cả hai', k), 'sharpe']:.2f}</td></tr>" for k, v in names.items())
    c, b, a = (s.loc[("cả hai", k)] for k in ("c", "sp500", "a"))
    body = ("<p>Mua đúng theo quy tắc của trang này từ 04/2011 tới 09/2024, cân lại mỗi quý, phí 0,1% mỗi lần giao dịch, chưa trừ thuế:</p>"
            "<div class='wide'><table><thead><tr><th>Cách làm</th><th>04/2011-2017: lãi/năm</th><th>giảm sâu nhất</th><th>2018-09/2024: lãi/năm</th>"
            f"<th>giảm sâu nhất</th><th>Sharpe cả kỳ</th></tr></thead><tbody>{rows}</tbody></table></div><h3>10.000 USD từ 2011 (thang log)</h3>"
            + curve_chart(curves) +
            f"<p><b>Vì sao không mua riêng mã tăng trưởng?</b> Cách đó chỉ lãi {pct(a['cagr'])}/năm. Sau mỗi đợt sập gần như không mã nào còn "
            "đạt bộ lọc, nên người làm theo giữ tiền mặt đúng lúc thị trường bật lại; và các mã được chọn cũng không lãi hơn mã khác.</p>"
            "<p class='warn'>Dữ liệu dừng trước 24/12/2024: đoạn sau đó là đề thi đã dùng một lần, không tính lại. 04/2011 tới 09/2024 là thời kỳ rất tốt của công ty "
            "lớn; quỹ 100 công ty lớn nhất từng thua S&amp;P 500 giai đoạn 2000-2012 (1,0% so 2,1%/năm). Quy tắc chọn 50 mã cũng được chốt sau khi đã biết điều này. "
            "Tính từ 1926 thì nhóm công ty lớn nhất không hơn thị trường: xem <a href='kiem_thu.html'>Kiểm thử</a>.</p>")
    out = (f"danh mục này lãi {pct(c['cagr'])}/năm so với {pct(b['cagr'])} của S&amp;P 500, nhưng khoảng 95% của chênh Sharpe là "
           f"{c['diff_low']:+.2f} đến {c['diff_high']:+.2f}, còn chứa 0. Nên hiểu là <b>ngang S&amp;P 500, chưa chứng minh được là hơn</b>.")
    return body, out


def explorer(d):
    t = d["table"].reset_index()
    t["w"] = t["s"].map(d["weights"])
    t[["n", "of", "weak"]] = [reasons(r) for _, r in t.iterrows()]
    keep = ["s", "sector", "w", "n", "of", "close", "vol", "worst", "since", "ret12", "ma", "pe", "pe_mid", "loss", "growth", "ok", "weak"]
    t["sector"] = t["sector"].map(lambda x: SECTORS.get(x, x))
    t = t[keep].astype(object).where(t[keep].notna(), None)
    return json.dumps(t.to_dict("records"), ensure_ascii=False, allow_nan=False, default=lambda v: v.item()).replace("</", "<\\/")


def price_paths(d):
    p, m = d["path"]["price"], d["path"]["ma"]
    clean = lambda f: {s: [None if pd.isna(v) else round(float(v), 2) for v in f[s]] for s in d["weights"].index}
    return json.dumps({"x": [f"{t:%Y-%m-%d}" for t in p.index], "p": clean(p), "m": clean(m)})


def build(path=OUT, d=None, write_log=True):
    d = d or compute()
    if write_log:
        log(d)
    t, w, m, last = d["table"], d["weights"], d["market"], d["last"]
    due = next_quarter(last)
    near = (due - last).days <= 14
    stats, curves = evidence()
    sector = w.groupby(t["sector"][w.index]).sum().sort_values(ascending=False)
    big = SECTORS.get(sector.index[0], sector.index[0])
    grow_html, good = growth_table(d)
    both = [s for s in good if s in w]
    flagged = [s for s in w.index if t.at[s, "flags"]]
    worst = d["stress"].sort_values("max_drawdown").iloc[-1]
    when = (f"Còn {(due - last).days} ngày là tới kỳ cân {due:%d/%m/%Y}. Chờ hết phiên đó, chạy lại dữ liệu, rồi mua theo bảng mới ở phiên kế tiếp."
            if near else f"Có thể mua theo bảng này, rồi cân lại ở kỳ {due:%d/%m/%Y}.")
    calm = "êm hơn" if m["vol"] < m["usual"] else "mạnh hơn"
    old_cap = [s for s in d["stale"] if s in w]

    answer = (
        f"<div class='answer'><p class='lead'>Mua <b>{len(w)} cổ phiếu</b> dưới đây theo đúng tỷ trọng, cân lại mỗi quý, không đòn bẩy.</p>"
        "<div class='tiles'>" + tile("5 mã lớn nhất", pct(w.head(5).sum(), digits=0), ", ".join(w.index[:5]))
        + tile("Khả năng lỗ sau 12 tháng", f"{100 * d['ahead'][MEANS[-1]]['lo0']:.0f}-{pct(d['ahead'][MEANS[0]]['lo0'], digits=0)}", f"tùy lãi trung bình là {MEANS[-1]:.0%} hay {MEANS[0]:.0%}/năm (giả định)")
        + tile("Đợt sập cũ nặng nhất", f"-{pct(worst['max_drawdown'], digits=0)}", f"nếu giữ danh mục này qua {worst['period']}")
        + tile("Độ tin cậy", "Ngang S&amp;P 500", "chưa chứng minh được là hơn") + "</div>"
        f"<p><b>Lúc nào mua:</b> {when}</p></div>{portfolio_map(d)}{pick_table(d)}"
        f"<p><button type='button' id='all'>Hiện đủ {len(w)} mã</button> <button type='button' id='copy'>Chép danh sách mã và tỷ trọng</button> <span id='copied' class='note' role='status'></span></p>"
        "<p class='note'>Dao động năm là dự báo cho tháng tới, quy ra năm. Số phép kiểm đạt chỉ tính trên những phép đo được. \"Điểm cần để ý\" không làm đổi tỷ trọng; lý do ở bước 3.</p>")

    s1 = ("<div class='tiles'>" + tile("S&amp;P 500 so trung bình 200 ngày", pct(m["ma"], True), "dương là đang trong xu hướng tăng")
          + tile("So đỉnh một năm", pct(m["high"], True)) + tile("Số mã trên trung bình 200 ngày", pct(m["breadth"], digits=0), "độ rộng của đợt tăng")
          + tile("Dao động dự báo tháng tới", pct(m["vol"], digits=0) + "/năm", f"bình thường {pct(m['usual'], digits=0)}, tức {calm} thường lệ")
          + "</div><p>Đã thử dùng trạng thái thị trường để ra vào (mô hình Markov hai trạng thái và trung bình 200 ngày, dữ liệu từ 1946). Cả hai "
          "giảm được mức sụt, nhưng ở 1946-1999 lãi trên mỗi phần rủi ro kém hơn cứ giữ. Vì vậy bước này <b>không</b> quyết định mua hay bán.</p>")
    o1 = f"giữ đầy đủ 100% cổ phiếu. Con số dao động {pct(m['vol'], digits=0)}/năm cho biết tháng tới nên chuẩn bị tinh thần tới đâu, và cách dự báo này dùng tiếp ở bước 5."

    s2 = ("<p>Có hai cách thu hẹp hơn 500 mã, và phép thử quyết định dùng cách nào.</p><h3>Cách A: lọc công ty tăng trưởng</h3>" + funnel(t)
          + f"<h3>Cách B: lấy {len(w)} công ty lớn nhất</h3><p>Xếp theo vốn hóa, mỗi công ty một mã. Không cần đoán công ty nào sẽ thắng: công ty lớn lên thì tự vào "
          "danh sách, nhỏ đi thì tự ra.</p>")
    o2 = (f"dùng cách B để chia vốn, vì cách A đứng một mình thua xa S&amp;P 500 (số ở bước 6). Cách A chuyển sang bước 3 làm phép kiểm sức khỏe từng công ty."
          + (f" {len(d['stale'])} mã chưa có số cổ phiếu mới nên dùng số cũ chỉnh theo giá; "
             + (f"trong đó {escape(', '.join(old_cap))} vào danh mục." if old_cap else "không mã nào đủ lớn để vào danh mục.") if d["stale"] else "")
          + (f" Không có vốn hóa: {escape(', '.join(d['no_cap']))}." if d["no_cap"] else ""))

    s3 = (f"<p>Mỗi mã trong danh mục được soi qua 6 phép kiểm của cách A; cột \"Số phép kiểm đạt\" ở bảng đầu trang là kết quả, chỉ đếm những phép đo được (ngân hàng, bảo hiểm và vài công ty không ghi lợi nhuận hoạt động nên thiếu biên lợi nhuận). {len(both)} mã vừa lớn vừa đạt đủ 6: "
          f"<b>{escape(', '.join(both)) or 'không có'}</b>. {len(flagged)} mã có cờ rủi ro: {escape(', '.join(flagged)) or 'không có'}.</p>"
          f"<h3>{len(good)} mã đạt đủ 6 phép kiểm</h3>" + grow_html
          + "<p class='note'>Đã thử thêm 7 tín hiệu khác (đà tăng phần dư, hồi quy về trung bình OU, xu hướng Kalman, biến động riêng, bất ngờ lợi nhuận, tăng trưởng, "
          "biên lợi nhuận) và một mô hình gộp: không cái nào dự báo được lãi ổn định ở cả hai giai đoạn. Xem <a href='phuong_phap.html'>Phương pháp mới</a>.</p>")
    o3 = ("nếu muốn tự chọn ít mã để tìm hiểu sâu, bắt đầu từ nhóm vừa lớn vừa đạt đủ 6. Nhưng số phép kiểm <b>không</b> làm tăng giảm tỷ trọng, "
          "vì trên quá khứ nó không dự báo được lãi.")

    s4 = (f"<p>Tỷ trọng theo vốn hóa, trần {core.LIMIT:.0%} một mã. Đã thử năm cách chia khác trên các mã qua bộ lọc (theo biến động, chia đều rủi ro, HRP, phương sai nhỏ "
          "nhất, CVaR nhỏ nhất): không cách nào vừa lãi trên rủi ro cao hơn vừa bớt sụt sâu ở cả hai giai đoạn.</p>"
          + bars([(SECTORS.get(k, k), v) for k, v in sector.items()], 0))
    o4 = f"nhóm {big.lower()} chiếm {pct(sector.iloc[0], digits=0)}" + (", vượt mức 30% thường coi là tập trung. Đây là rủi ro lớn nhất của danh mục, nên bước 5 thử nó." if sector.iloc[0] > CONCENTRATED else ", chưa vượt mức 30%.")

    stress = "".join(f"<tr><td>{r.period}</td><td>{pct(getattr(r, '_2'), True)}</td><td>-{pct(r.max_drawdown)}</td><td>{escape(r.uncovered) or 'không'}</td></tr>"
                     for r in d["stress"].itertuples())
    s5 = ("<div class='tiles'>" + tile("Beta so S&amp;P 500", f"{m['beta']:.2f}", "S&amp;P 500 đi 1% thì danh mục thường đi chừng này %")
          + tile("Dao động dự báo", pct(d["total_vol"], digits=0) + "/năm", f"S&amp;P 500: {pct(m['vol'], digits=0)}")
          + tile("Ngày xấu (1 trong 20)", f"-{pct(d['var'][0])}", f"trung bình các ngày xấu đó: -{pct(d['var'][1])}") + "</div>"
          "<h3>Mã nào tạo ra nhiều rủi ro nhất</h3>" + bars([(f"{s} (vốn {pct(w[s], digits=1)})", v) for s, v in d["share"].head(8).items()])
          + "" + year_ahead(d["ahead"]) + "<h3>Giữ danh mục này qua các đợt giảm cũ</h3><div class='wide'><table><thead><tr><th>Đợt</th><th>Lãi lỗ</th><th>Giảm sâu nhất</th>"
          f"<th>Mã chưa niêm yết lúc đó (tính là tiền mặt nếu không ghi khác)</th></tr></thead><tbody>{stress}</tbody></table></div>"
          "<p class='note'>Đây là các công ty thắng cuộc của hôm nay nhìn ngược về trước, nên số thật có thể xấu hơn.</p>")
    top3 = d["share"].head(3)
    o5 = (f"{escape(', '.join(top3.index))} chiếm {pct(top3.sum(), digits=0)} rủi ro với {pct(w[top3.index].sum(), digits=0)} vốn. Chỉ nên bỏ vào số tiền chịu được mức sụt "
          f"{pct(max(worst['max_drawdown'], 0.3), digits=0)} trở lên mà không phải bán.")
    s6, o6 = evidence_step(stats, curves)
    s7 = ("<ol><li><b>Mua:</b> " + when + "</li><li><b>Trong quý:</b> không làm gì. Chưa thử cắt lỗ hay chốt lời, nên trang không đặt mức.</li>"
          "<li><b>Cuối mỗi quý:</b> chạy <code>run.py update</code> rồi <code>run.py watchlist</code>, mở lại trang, bán mã rớt khỏi danh sách, mua mã mới, "
          "đưa phần còn lại về đúng tỷ trọng.</li><li><b>Không</b> dùng x2, x3: đợt sụt như 2008 là đủ cháy tài khoản.</li></ol>"
          "<p>Đối chiếu giá lúc đặt lệnh ở trang <a href='watchlist.html'>Giá và theo dõi</a>. Vốn nhỏ cần sàn cho mua cổ phiếu lẻ.</p>")
    find = ("<h2 id='tra'>Tra mã bất kỳ trong S&amp;P 500</h2><div class='filters'><label>Tìm mã <input type='search' id='q' size='8'></label>"
            "<label>Ngành <select id='sec'><option value=''>tất cả</option></select></label><label><input type='checkbox' id='f-ok'> đạt đủ 6 phép kiểm</label>"
            "<label><input type='checkbox' id='f-in'> có trong danh mục</label><label>Sắp xếp <select id='sort'><option value='n'>đạt nhiều phép kiểm trước</option>"
            "<option value='w'>tỷ trọng lớn trước</option><option value='growth'>doanh thu tăng mạnh trước</option><option value='pe'>P/E thấp trước</option>"
            "<option value='vol'>ít biến động trước</option></select></label></div><p id='count' class='note' role='status'></p><div class='wide'><table id='screen'><thead><tr>"
            "<th>Mã</th><th>Ngành</th><th>Tỷ trọng</th><th>Đạt</th><th>Giá đóng cửa</th><th>Biến động năm qua</th><th>Từng giảm sâu nhất</th><th>12 tháng qua</th><th>So TB 200 ngày</th>"
            "<th>P/E (giữa ngành)</th><th>Doanh thu</th><th class='l'>Điểm yếu</th></tr></thead><tbody></tbody></table></div>")
    steps = [("Thị trường đang thế nào", s1, o1), ("Từ hơn 500 mã còn lại mã nào", s2, o2), ("Từng công ty có khỏe không", s3, o3), ("Chia vốn", s4, o4),
             ("Danh mục này có thể mất bao nhiêu", s5, o5), ("Quá khứ nói gì về cách làm này", s6, o6)]
    flow = "<ol class='flow'>" + "".join(f"<li><a href='#b{i}'>{title}</a></li>" for i, (title, _, _) in enumerate(steps, 1)) + "<li><a href='#b7'>Làm gì tiếp</a></li></ol>"
    body = (f"<p class='note'>Dữ liệu tới {last:%d/%m/%Y}. Đây là công cụ tính, không phải tư vấn đầu tư cá nhân.</p>" + answer
            + "<h2>Kết luận trên đến từ đâu</h2>" + flow + "".join(step(i, *x) for i, x in enumerate(steps, 1))
            + f"<section class='step' id='b7'><h2><span class='num'>7</span>Làm gì tiếp</h2>{s7}</section>" + find)
    page = style.document("Mua gì, bao nhiêu và vì sao", body, "phan_bo.html", CSS, style.plotly(path.parent))
    page = page.replace("</body>", f"<script type='application/json' id='data'>{explorer(d)}</script><script type='application/json' id='path'>{price_paths(d)}</script><script>{JS}</script></body>")
    english.save(path, page)
    return path


CSS = charts.CSS + """.answer{border:1px solid var(--accent);border-radius:12px;padding:6px 18px 10px;margin:12px 0;background:var(--accent-soft)}
.lead{font-size:18px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:10px 0}
.tile{border:1px solid var(--line);border-radius:10px;padding:10px 14px;background:var(--bg)}.tile span,.tile small{display:block;font-size:13px;color:var(--muted)}
.tile b{display:block;font-size:24px;line-height:1.3}td small{display:block;color:var(--muted);font-size:12px}.l{text-align:left!important;white-space:normal!important}
td.l{min-width:220px}td.w{font-weight:600}#plan tbody tr:hover,#screen tbody tr:hover{background:var(--panel)}
.flow{display:flex;flex-wrap:wrap;gap:8px;list-style:none;padding:0;counter-reset:f}.flow li{counter-increment:f}
.flow a{display:block;border:1px solid var(--line);border-radius:8px;padding:6px 12px;text-decoration:none;font-size:14px}.flow a::before{content:counter(f) ". "}
.step{border-top:1px solid var(--line);margin-top:28px;scroll-margin-top:70px}.step h2{margin-top:18px}.num{display:inline-grid;place-items:center;width:28px;height:28px;border-radius:50%;
background:var(--accent-soft);color:var(--link);font-size:15px;margin-right:10px}.out{background:var(--panel);border-radius:8px;padding:10px 14px}
.bars{display:grid;gap:6px;max-width:760px}.bars div{display:grid;grid-template-columns:minmax(150px,280px) 1fr 56px;gap:10px;align-items:center;font-size:14px}
.bars i{display:block;height:12px}.bars u{display:block;height:100%;background:var(--accent);border-radius:0 4px 4px 0;min-width:2px}.bars b{text-align:right;font-variant-numeric:tabular-nums}
#plan .open{border:0;background:none;padding:0;font-weight:700;color:var(--link);cursor:pointer;text-decoration:underline;text-underline-offset:3px}tr.chart td{position:static;white-space:normal}
#copy,#all{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:7px 14px;cursor:pointer}
.filters{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:8px 0}#plan{width:100%}
@media(max-width:600px){.tiles{grid-template-columns:1fr 1fr}.tile{padding:8px 10px}.tile b{font-size:19px}.bars div{grid-template-columns:130px 1fr 50px}th:first-child,td:first-child{min-width:92px}}"""

JS = """
const D = JSON.parse(document.getElementById('data').textContent), $ = s => document.querySelector(s);
const pc = (v, n = 1) => v == null ? '—' : (v * 100).toLocaleString('vi-VN', {maximumFractionDigits: n}) + '%';
const sg = v => v == null ? '—' : (v > 0 ? '+' : '') + pc(v), num = v => v.toLocaleString('vi-VN', {maximumFractionDigits: 2});
function screen() {
  const q = $('#q').value.trim().toUpperCase(), sec = $('#sec').value, k = $('#sort').value, up = k === 'pe' || k === 'vol';
  const a = D.filter(x => q ? x.s.includes(q) : (!sec || x.sector === sec) && (!$('#f-ok').checked || x.ok) && (!$('#f-in').checked || x.w));
  a.sort((x, y) => (x[k] == null) - (y[k] == null) || (up ? x[k] - y[k] : y[k] - x[k]) || (y.growth ?? -9) - (x.growth ?? -9));
  $('#count').textContent = a.length + ' mã' + (a.length > 30 ? ', hiện 30 mã đầu.' : '.') + (q ? ' Đang tìm theo tên nên bỏ qua bộ lọc khác.' : '');
  $('#screen tbody').replaceChildren(...a.slice(0, 30).map(x => { const r = document.createElement('tr');
    [x.s, x.sector, pc(x.w, 2), x.n + '/' + x.of, num(x.close), pc(x.vol, 0), '-' + pc(x.worst, 0) + ' (từ ' + x.since + ')', sg(x.ret12), sg(x.ma),
      (x.pe ? num(+x.pe.toFixed(1)) : x.loss ? 'lỗ' : '—') + (x.pe_mid ? ' (' + num(+x.pe_mid.toFixed(1)) + ')' : ''), sg(x.growth), x.weak || 'không'].forEach((v, i) => {
        const c = document.createElement('td'); c.textContent = v; if (i === 1 || i === 11) c.className = 'l'; if (!i) c.style.fontWeight = 600; r.append(c); });
    return r; }));
}
for (const s of [...new Set(D.map(x => x.sector))].filter(Boolean).sort((a, b) => a.localeCompare(b, 'vi'))) $('#sec').append(new Option(s, s));
for (const i of document.querySelectorAll('.filters input,.filters select')) i.oninput = screen;
$('#copy').onclick = async () => {
  const text = D.filter(x => x.w).sort((a, b) => b.w - a.w).map(x => x.s + '\\t' + (x.w * 100).toFixed(2) + '%').join('\\n');
  try { await navigator.clipboard.writeText(text); }
  catch (e) { const t = document.createElement('textarea'); t.value = text; document.body.append(t); t.select(); document.execCommand('copy'); t.remove(); }
  $('#copied').textContent = 'Đã chép.';
};
screen();
const P = JSON.parse($('#path').textContent), more = on => { document.querySelectorAll('#plan .more').forEach(r => r.hidden = !on); $('#all').hidden = on; };
$('#all').onclick = () => more(true);
function chart(b, force) {
  const row = b.closest('tr'), open = b.getAttribute('aria-expanded') === 'true', s = b.dataset.s;
  if (open) { if (!force) { row.nextElementSibling.remove(); b.setAttribute('aria-expanded', false); } return; }
  const r = document.createElement('tr'), c = document.createElement('td'), box = document.createElement('div');
  r.className = 'chart'; c.colSpan = 7; box.style.maxWidth = 'min(100%, calc(100vw - 48px))'; c.append(box); r.append(c); row.after(r); b.setAttribute('aria-expanded', true);
  Plotly.newPlot(box, [{x: P.x, y: P.p[s], name: s, line: {color: '#257de0', width: 2}}, {x: P.x, y: P.m[s], name: 'Trung bình 200 ngày', line: {color: '#888888', width: 2, dash: 'dash'}}],
    {height: 260, separators: ',.', hovermode: 'x unified', margin: {l: 48, r: 8, t: 36, b: 28}, legend: {orientation: 'h', y: 1.18}, title: '',
     xaxis: {fixedrange: true, tickformat: '%m/%y'}, yaxis: {fixedrange: true}}, {responsive: true, displayModeBar: false});
}
for (const b of document.querySelectorAll('.open')) b.onclick = () => chart(b);
for (const a of document.querySelectorAll('.map a')) a.onclick = e => { e.preventDefault(); const r = document.getElementById(a.hash.slice(1));
  if (r.hidden) more(true); chart(r.querySelector('.open'), true); r.scrollIntoView({block: 'center'}); r.querySelector('.open').focus({preventScroll: true}); };
"""
