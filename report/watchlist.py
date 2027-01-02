"""report/watchlist.html (PLAN mục 13): một trang tự chứa, mở bằng file:// không cần mạng (trừ khung giá trực tiếp).

Đọc giá mới nhất để xếp hạng và đề danh mục; hiệu suất chiến lược chỉ lấy trước mốc holdout.
"""
from html import escape

import pandas as pd

from data import io
from alpha import ml
from alpha.plans import MA_DAYS
from data.config import ROOT, load_config
from features.price import price_features, wide
from monitor import check, strategy
from report import decision, english, live, style

OUT = ROOT / "report" / "watchlist.html"
MARKETS = {"stocks": "Cổ phiếu Mỹ", "crypto": "Crypto"}
COMPONENTS = {"stocks": {"momentum": "Đà tăng", "quality": "Chất lượng", "value": "Định giá"},
              "crypto": {"mom_6": "Lãi 6 tháng", "ma_ratio": "Cách TB 200 ngày"}}
# Mô hình ML: thành phần là đóng góp (SHAP) của từng nhóm đặc trưng vào hạng dự đoán, đơn vị điểm phần trăm
ML_GROUPS = {"g_price": ("Do giá", ["mom_1", "mom_3", "mom_6", "mom_12", "mom_12_1", "rev_1"]),
             "g_risk": ("Do rủi ro, thanh khoản", ["vol", "beta", "adv"]),
             "g_fund": ("Do tài chính", ["roe", "gross_margin", "op_margin", "net_margin", "fcf_margin",
                                         "rev_growth", "accruals"]),
             "g_value": ("Do định giá", ["ep", "bp"])}
WORDS = {"momentum": ("đà tăng mạnh", "đà tăng yếu"), "quality": ("chất lượng cao", "chất lượng thấp"),
         "value": ("định giá rẻ", "định giá đắt")}
FLAGS = {
    "biến động cao": "giá dao động mạnh: độ lệch chuẩn lợi nhuận ngày trong một năm, quy ra năm, vượt ngưỡng.",
    "giảm sâu": "trong 6 tháng qua từng giảm từ đỉnh xuống đáy quá ngưỡng.",
    "thanh khoản thấp": "giá trị giao dịch trung bình mỗi ngày dưới ngưỡng, mua bán dễ bị trượt giá.",
    "lợi nhuận âm": "công ty lỗ trong 4 quý gần nhất theo hồ sơ SEC.",
    "dữ liệu cũ": "mã này thiếu giá mới so với phần còn lại của thị trường.",
    "vượt giới hạn": "tỷ trọng mã hoặc ngành trong danh mục giả lập vượt giới hạn ở config/risk.yaml.",
}
TERMS = {
    "Điểm": "tổng hợp các thành phần; chỉ để xếp hạng trong cùng ngày, không phải xác suất lãi.",
    "Đà tăng, chất lượng, định giá": "so với các mã cùng ngày: 0 là trung bình, dương là tốt hơn (đơn vị độ lệch "
                                     "chuẩn). Đã trừ ảnh hưởng ngành và quy mô công ty.",
    "Lãi 1, 12 tháng": "giá thay đổi (gồm cổ tức) tính tới ngày dữ liệu. Là quá khứ, không báo trước tương lai.",
    "Giảm sâu 6T": "mức giảm lớn nhất từ đỉnh xuống đáy trong 6 tháng.",
    "Biến động": "độ dao động giá quy ra một năm.",
    "Thanh khoản": "giá trị giao dịch trung bình mỗi ngày (USD).",
    "Hạng dự đoán": "mô hình đoán mã này đứng ở đâu trong ngành về lợi nhuận 3 tháng tới, thang 0-100: 50 là "
                    "trung bình, 100 là cao nhất. Sai số rất lớn, không phải xác suất lãi.",
    "Do giá, rủi ro, tài chính, định giá": "mỗi nhóm thông tin đẩy hạng dự đoán lên (+) hay kéo xuống (-) bao "
                                           "nhiêu điểm (phương pháp SHAP).",
    "Tỷ trọng": "phần vốn của danh mục giả lập đặt vào mã này.",
    "Trung bình 200 ngày": "giá trung bình 200 phiên gần nhất; giá nằm trên được coi là đang trong xu hướng tăng.",
}


def reason(market, row, components):
    if market == "crypto":
        return (f"trên trung bình 200 ngày {row['ma_ratio']:.0%}, lãi 6 tháng {row['mom_6']:+.0%} "
                f"(xếp thứ {int(row['rank'])})")
    parts = sorted(((row[c], c) for c in components if pd.notna(row[c])), key=lambda x: -abs(x[0]))
    words = [f"{WORDS[c][0] if v > 0 else WORDS[c][1]} ({v:+.1f})" for v, c in parts if abs(v) >= 0.3]
    return "; ".join(words) if words else "mọi thành phần quanh mức trung bình"


def ml_table(state):
    """(bảng điểm ML tại ngày tín hiệu mới nhất, ngày) với đóng góp theo nhóm và lý do."""
    bundle, choice = state["bundle"], state["choices"].sort_values("year").iloc[-1]
    day = bundle["features"]["date"].max()
    held = state["data"]["prices"]
    held = held[held["symbol"].isin(bundle["features"]["symbol"].unique())][["date", "symbol", "adj_close"]]
    cfg = load_config("strategy")["ml"]
    out = ml.latest_reasons(bundle["features"], held, cfg, choice["model"], choice["params_dict"], asof=day,
                            start=cfg["start"])
    for key, (_, columns) in ML_GROUPS.items():
        out[key] = out[columns].sum(axis=1) * 100
    out["score"] = (out["score"] + 0.5) * 100
    out["reason"] = "kéo lên nhiều nhất: " + out["reasons"].where(out["reasons"] != "", "không có")
    return out[["symbol", "score", *ML_GROUPS, "reason"]].assign(signal_date=day), day


def rows_for(market, state):
    """Mã điểm cao nhất ở cuối tháng gần nhất đã đủ dữ liệu (điểm của chiến lược chọn mã, không thì công thức gốc)."""
    data, prices = state["data"], state["data"]["prices"]
    bundle = strategy.reference_bundle(market, data)
    scores = bundle["scores"]
    size = load_config("strategy")[market]["watchlist_size"]
    use_ml = strategy.spec(market)["name"] == "ml"
    if use_ml:
        scores, score_date = ml_table(state)
    elif market == "crypto":
        # ngày tín hiệu mới nhất có thể không coin nào đạt xu hướng: không lùi về kỳ cũ
        score_date = bundle["features"]["date"].max()
    else:
        score_date = scores["signal_date"].max()
    top = scores[scores["signal_date"] == score_date].sort_values(["score", "symbol"], ascending=[False, True])
    top = top.head(size).reset_index(drop=True)
    if top.empty:
        return top, score_date
    names = top["symbol"].tolist()
    held = prices[prices["symbol"].isin(names)]
    last = prices["date"].max()
    cfg = load_config("data")["universe"][market]
    window = cfg["adv_window_days"] if market == "stocks" else cfg["volume_window_days"]
    adj = wide(held, "adj_close")
    # mã thiếu giá đúng ngày cuối: tính tại ngày cuối của chính nó
    ends = held.groupby("symbol")["date"].max()
    pf = pd.concat([price_features(held[held["symbol"].isin(g.index)], data["benchmark"], [day], market, window)
                    for day, g in ends.groupby(ends)], ignore_index=True).set_index("symbol")
    recent = adj[adj.index > last - pd.DateOffset(months=6)]
    dd = -(recent / recent.cummax() - 1).min()
    calendar = pd.DatetimeIndex(sorted(prices["date"].unique()))
    flags_cfg = load_config("risk")["alerts"]["flags"]
    limits = load_config("risk")["limits"][market]
    weights = {} if state["stop"] else state["weights"]
    sectors = bundle["sectors"] or {}
    sector_weight = pd.Series(weights, dtype=float).groupby(lambda s: sectors.get(s, "Unknown")).sum()

    top["rank"] = range(1, len(top) + 1)
    top["sector"] = [sectors.get(s, "") for s in names]
    if use_ml:
        COMPONENT_KEYS = {k: v[0] for k, v in ML_GROUPS.items()}
    else:
        COMPONENT_KEYS = COMPONENTS[market]
    top.attrs["components"] = COMPONENT_KEYS
    for column in ("mom_1", "mom_12", "vol", "adv"):
        top[column] = pf[column].reindex(names).to_numpy()
    top["dd6"] = dd.reindex(names).to_numpy()
    top["weight"] = [weights.get(s, 0.0) for s in names]
    ep = None
    if market == "stocks":
        features = bundle["features"]
        ep = features[features["date"] == features["date"].max()].set_index("symbol")["ep"]
    flags = []
    for row in top.itertuples():
        f = []
        if row.vol > flags_cfg["volatility"][market]:
            f.append("biến động cao")
        if row.dd6 > flags_cfg["drawdown_6m"][market]:
            f.append("giảm sâu")
        if row.adv < flags_cfg["min_adv_usd"][market]:
            f.append("thanh khoản thấp")
        if ep is not None and ep.get(row.symbol, 0) < 0:
            f.append("lợi nhuận âm")
        if len(calendar) - 1 - calendar.get_indexer([ends[row.symbol]])[0] > load_config("risk")["alerts"][
                "stale_data_days"]:
            f.append("dữ liệu cũ")
        if row.weight and (row.weight > limits["max_weight"] + 1e-6 or
                           (market == "stocks" and sector_weight.get(row.sector or "Unknown", 0)
                            > limits["max_sector_weight"] + 1e-6)):
            f.append("vượt giới hạn")
        flags.append(f)
    top["flags"] = flags
    if not use_ml:
        top["reason"] = [reason(market, r, COMPONENTS[market]) for r in top.to_dict("records")]
    return top, score_date


def _pct(v, sign=True):
    return "—" if pd.isna(v) else f"{v:+.1%}" if sign else f"{v:.1%}"


def _money(v):
    if pd.isna(v):
        return "—"
    return f"{v / 1e9:,.1f} tỷ" if v >= 1e9 else f"{v / 1e6:,.0f} triệu"


def table_html(market, top, stop):
    components = top.attrs["components"]
    score_label = "Hạng dự đoán (0-100, 50 = trung bình)" if "g_price" in components else "Điểm"
    columns = [("rank", "Hạng"), ("symbol", "Mã"), ("score", score_label), *components.items(), ("mom_1", "Lãi 1 tháng"),
               ("mom_12", "Lãi 12 tháng"), ("dd6", "Giảm sâu 6T"), ("vol", "Biến động"), ("adv", "Thanh khoản")]
    if market == "stocks":
        columns.append(("sector", "Ngành"))
    columns += [("weight", "Tỷ trọng"), ("flags", "Cờ rủi ro"), ("reason", "Lý do")]
    body = []
    for row in top.to_dict("records"):
        cells = []
        for key, label in columns:
            v = row[key]
            sort = v
            if key in ("rank",):
                text = str(int(v))
            elif key == "symbol":
                text = f"<b>{escape(v)}</b>"
            elif key == "score" and "g_price" in components:
                text = f"{v:.0f}"
            elif key in ML_GROUPS:
                text = f"{v:+.1f}"
            elif key in ("score", "momentum", "quality", "value"):
                text = f"{v:+.2f}"
            elif key in ("mom_1", "mom_12", "mom_6", "ma_ratio"):
                text = _pct(v)
            elif key in ("dd6", "vol"):
                text = _pct(v, sign=False)
            elif key == "adv":
                text = _money(v)
            elif key == "weight":
                text = "—" if stop or not v else f"{v:.1%}"
            elif key == "flags":
                sort = len(v)
                text = "".join(f"<details class='flag'><summary>{f}</summary>{FLAGS[f]}</details>" for f in v) or "không"
            else:
                text = escape(str(v))
            attr = "" if pd.isna(sort) else escape(str(sort))
            cells.append(f"<td data-k='{key}' data-l='{label}' data-v='{attr}'>{text}</td>")
        body.append(f"<tr tabindex='0' data-held='{int(row['weight'] > 0)}' data-flags='{len(row['flags'])}' "
                    f"data-sector='{escape(row['sector'])}'>{''.join(cells)}</tr>")
    options = "".join(f"<option value='{k}'>{label}</option>" for k, label in columns if k != "reason")
    sector = ""
    if market == "stocks":
        items = "".join(f"<option>{escape(s)}</option>" for s in sorted(set(top["sector"]) - {""}))
        sector = f"<label>Ngành <select class='f-sector'><option value=''>tất cả</option>{items}</select></label>"
    controls = (f"<div class='controls'><label>Tìm mã <input class='f-text' type='search' size='8'></label>{sector}"
                "<label>Sắp xếp <select class='f-sort'>" + options + "</select></label>"
                "<button type='button' class='f-dir'>tăng dần</button>"
                "<label><input type='checkbox' class='f-held'> chỉ mã trong danh mục</label>"
                "<label><input type='checkbox' class='f-clean'> chỉ mã không có cờ</label></div>")
    head = "".join(f"<th data-k='{k}' tabindex='0'>{label}</th>" for k, label in columns)
    return (f"{controls}<p class='none' hidden>Không có mã nào khớp bộ lọc.</p>"
            "<p class='tap note'>Chạm vào một thẻ để xem đủ số liệu.</p>"
            f"<div class='wide'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
            "</table></div>")


INLINE = {
    "nghịch đảo biến động": "mã dao động mạnh được chia ít vốn hơn, mã êm hơn được nhiều vốn hơn.",
    "học cuốn chiếu": "mỗi năm mô hình học lại, chỉ từ dữ liệu đã có trước đó, rồi mới đoán năm tiếp theo.",
    "tối ưu": "máy chọn tỷ trọng sao cho điểm cao nhưng rủi ro và lượng mua bán vừa phải, trong các giới hạn.",
    "Sharpe": "lãi vượt lãi gửi không rủi ro, chia cho độ dao động; càng cao càng tốt.",
}


def explain(text):
    """Gắn giải thích (hiện khi chạm hoặc di chuột) vào lần xuất hiện đầu của mỗi thuật ngữ."""
    for term, meaning in INLINE.items():
        text = text.replace(term, f"<span class='term' tabindex='0'>{term}<span class='tip'> ({meaning})</span></span>", 1)
    return text


def holdout_sentence(market, path=ROOT / "report" / "holdout.csv"):
    """Một câu kết quả kiểm cuối của đúng chiến lược đang chọn, đọc từ holdout.csv (không tính lại)."""
    if not path.exists():
        return ""
    s = strategy.spec(market)
    kind = {"goc": "formula"}.get(s["name"], s["name"])
    plans = [p for p in load_config("strategy")["holdout"]["plans"] if p["group"] == market]
    wanted = [p for p in plans if p["kind"] == kind
              and all(p.get(k) == s.get(k) for k in ("model", "method", "symbols"))]
    table = pd.read_csv(path, dtype={"id": str, "group": str})
    table = table[table["group"] == market].set_index("id")
    bench = table[table["benchmark"].astype(bool)]
    if not wanted or wanted[0]["id"] not in table.index or bench.empty:
        return "<p class='warn'>Chiến lược đang chọn không nằm trong danh sách đã kiểm trên giai đoạn để riêng.</p>"
    mine, ref = table.loc[wanted[0]["id"]], bench.iloc[0]
    name = {"stocks": "S&amp;P 500", "crypto": "BTC"}[market]
    word = "HƠN" if mine["total_return"] > ref["total_return"] else "THUA"
    unsure = "" if pd.isna(mine["diff_low"]) or not mine["diff_low"] < 0 < mine["diff_high"] else \
        " Chênh lệch này chưa phân biệt được với may rủi."
    loss = " Vẫn lỗ." if mine["total_return"] < 0 else ""
    start, end = pd.Timestamp(mine["from"]), pd.Timestamp(mine["to"])
    return (f"<div class='verdict'><b>Kiểm cuối, chạy một lần trên giai đoạn để riêng {start:%m/%Y} đến "
            f"{end:%m/%Y}:</b> cả giai đoạn chiến lược này {_pct(mine['total_return'])}, {name} "
            f"{_pct(ref['total_return'])}: {word} mốc; giảm sâu nhất {_pct(mine['max_drawdown'], False)} so "
            f"{_pct(ref['max_drawdown'], False)}.{loss}{unsure}</div>")


def backtest_html(market):
    stats, (start, end), bench = strategy.backtest_summary(market)
    bench = {"^SP500TR": "S&P 500", "BTCUSDT": "BTC"}.get(bench, bench)
    rows, verdict = [], []
    for scenario, label in (("base", "Phí bình thường"), ("cost2x", "Phí gấp đôi")):
        mine, ref = stats[scenario]
        for name, s in (("Chiến lược", mine), (f"Mốc {bench}", ref)):
            rows.append(f"<tr><td>{name}, {label.lower()}</td><td>{_pct(s['cagr'])}</td><td>{s['sharpe']:.2f}</td>"
                        f"<td>{_pct(s['max_drawdown'], False)}</td></tr>")
    mine, ref = stats["base"]
    if strategy.spec(market)["name"] == "benchmark":
        verdict = "Chiến lược đang chọn chính là mốc."
    else:
        gap = mine["sharpe"] - ref["sharpe"]
        word = "ngang" if abs(gap) < 0.05 else "THUA" if gap < 0 else "hơn"  # ngưỡng 0,05: giả định
        verdict = (f"{'THUA' if mine['cagr'] < ref['cagr'] else 'Hơn'} mốc về lãi mỗi năm ({_pct(mine['cagr'])} so "
                   f"{_pct(ref['cagr'])}); {word} mốc về Sharpe ({mine['sharpe']:.2f} so {ref['sharpe']:.2f}).")
        if mine["cagr"] > ref["cagr"] or mine["sharpe"] > ref["sharpe"]:
            verdict += " Riêng kết quả này chưa phải bằng chứng là hơn mốc."
    return (f"<div class='verdict'><b>Backtest {start:%m/%Y} đến {end:%m/%Y} (trước giai đoạn để riêng):</b> "
            f"{explain(verdict)}</div><div class='wide'><table class='small'><thead><tr><th>Đường</th><th>Lãi/năm</th><th>Sharpe</th>"
            f"<th>Giảm sâu nhất</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def trend_html(market, state):
    """Trạng thái từng mã của chiến lược lọc xu hướng."""
    s = strategy.spec(market)
    prices = state["data"]["benchmark"] if market == "stocks" else state["data"]["prices"]
    adj = wide(prices[prices["symbol"].isin(s["symbols"])], "adj_close")
    mean = adj.rolling(MA_DAYS, min_periods=int(0.95 * MA_DAYS)).mean()
    day = state["signal_date"]
    rows = "".join(
        f"<tr><td>{escape(c)}</td><td>{'giữ' if c in state['weights'] else 'đứng ngoài (tiền mặt)'}</td>"
        f"<td>{_pct(adj.at[day, c] / mean.at[day, c] - 1)}</td>"
        f"<td>{_pct(adj[c].iloc[-1] / mean[c].iloc[-1] - 1)}</td></tr>" for c in s["symbols"])
    return ("<p><b>Trạng thái theo quy tắc trung bình 200 ngày</b></p><div class='wide'><table class='small trend'><thead>"
            f"<tr><th>Mã</th><th>Đang</th><th>Cách TB lúc xét ({day:%d/%m})</th><th>Cách TB mới nhất</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


def bottom_line(market):
    """Điều phải đọc trước mọi bảng."""
    note = strategy.spec(market).get("note", "")
    return (f"<div class='bottom'><b>Đây là bảng theo dõi, không phải danh sách nên mua.</b> {escape(note)}</div>"
            if note else "")


def spread_note(top):
    """Cảnh báo khi điểm các mã đầu bảng gần như bằng nhau."""
    if "g_price" not in top.attrs.get("components", {}) or len(top) < 2:
        return ""
    low, high = top["score"].min(), top["score"].max()
    if high - low > 5:
        return ""
    return (f"<p class='warn'>Điểm của {len(top)} mã này chỉ từ {low:.0f} đến {high:.0f} trên thang 0-100: mô hình gần "
            "như không phân biệt được chúng, thứ hạng trong bảng ít ý nghĩa.</p>")


def portfolio_html(state, score_date=None):
    if state["stop"]:
        why = "".join(f"<li>{escape(a.kind)}: {escape(a.message)}</li>" for a in state["alerts"] if a.stop)
        return f"<div class='stop'><b>Không xuất danh mục mới.</b><ul>{why}</ul></div>"
    weights = state["weights"]
    cash = 1 - sum(weights.values())
    items = [f"<li><b>{escape(s)}</b> {w:.1%}</li>" for s, w in sorted(weights.items(), key=lambda x: (-x[1], x[0]))]
    if cash > 0.001:
        items.append(f"<li><b>Tiền mặt</b> {cash:.1%}</li>")
    older = ""
    if score_date is not None and score_date > state["signal_date"]:
        older = (f"<p class='note'>Danh mục chỉ đổi ở kỳ cân lại; bảng điểm phía dưới mới hơn ({score_date:%d/%m/%Y}) "
                 "nên hai danh sách khác nhau.</p>")
    return (f"<p><b>Danh mục giả lập đang giữ</b> (theo tín hiệu {state['signal_date']:%d/%m/%Y}):</p>"
            f"<ul class='chips'>{''.join(items)}</ul>{older}")


def tab_html(market, state, plan=None):
    """plan: Series tỷ trọng của trang Mua gì; có thì giá trực tiếp đứng đầu, mô hình cũ gấp lại phía dưới."""
    top, score_date = rows_for(market, state)
    lead = "" if plan is None else plan_html(plan, state["data"]["prices"])
    parts = [f"<div class='intro'>Dữ liệu tới <b>{state['last']:%d/%m/%Y}</b>. Chiến lược: "
             f"{explain(escape(strategy.describe(market)))}.</div>",
             bottom_line(market), holdout_sentence(market), backtest_html(market),
             portfolio_html(state, score_date if strategy.picks_names(market) else None)]
    if strategy.spec(market)["name"] == "trend" and not state["stop"]:
        parts.append(trend_html(market, state))
    parts += [f"<p class='warn'>{escape(a.kind)}: {escape(a.message)}</p>"
              for a in check.drift_report(market)[1]]
    if not strategy.picks_names(market):
        parts.append("<p class='warn'>Chiến lược này không chọn từng mã. Bảng dưới xếp theo công thức gốc, CHỈ ĐỂ "
                     "THAM KHẢO, không phải thứ đang giữ.</p>")
    if plan is None:
        parts.append(live.html(market, state["data"]["prices"], top["symbol"].tolist() if len(top) else []))
    terms = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in TERMS.items())
    parts.append(f"<h3>{len(top)} mã đứng đầu, điểm tính ngày {score_date:%d/%m/%Y}</h3>"
                 f"<details><summary>Giải thích các cột</summary><dl>{terms}</dl></details>")
    if top.empty:
        parts.append("<p>Không coin nào đang trên trung bình 200 ngày ở kỳ này: công thức gốc giữ toàn tiền mặt.</p>")
    else:
        parts.append(spread_note(top))
        parts.append(table_html(market, top, state["stop"]))
        outside = [s for s in state["weights"] if s not in set(top["symbol"])]
        if outside and not state["stop"] and strategy.picks_names(market):
            parts.append(f"<p class='note'>Đang giữ nhưng không còn trong bảng (chọn từ kỳ cân lại trước): "
                         f"{escape(', '.join(sorted(outside)))}.</p>")
    if plan is None:
        return "".join(parts)
    return (lead + "<details class='old'><summary><b>Mô hình chọn mã cũ và danh mục giả lập của nó (đã thua S&amp;P 500, chỉ để đối chứng)</b></summary>"
            + "".join(parts) + "</details>")


def plan_html(plan, prices):
    return ("<p>Danh mục ở trang <a href='phan_bo.html'>Mua gì</a>, xếp theo tỷ trọng, kèm giá lúc này. Các mã khác có giá trực tiếp nằm phía dưới.</p>"
            + live.html("stocks", prices, plan.index.tolist(), plan))


CSS = style.THEME + """body{max-width:1400px}h1{font-size:26px;margin:4px 0}.note{color:var(--muted)}.warn{border-left:4px solid var(--warn);background:var(--warn-soft);
border-radius:0 8px 8px 0;padding:8px 14px}.bottom{border:1px solid var(--line);background:var(--panel);border-radius:8px;padding:8px 14px;margin:12px 0}
.old{border:1px solid var(--line);border-radius:8px;padding:8px 14px;margin:20px 0}.tap{display:none}.stop{border:2px solid var(--bad);border-radius:8px;padding:8px 14px}
.verdict{border-left:4px solid var(--accent);padding:4px 12px}
table{border-collapse:collapse;font-size:13px;width:100%}td,th{border-bottom:1px solid var(--line);padding:5px 7px;
text-align:right;vertical-align:top}th{cursor:pointer;background:var(--panel)}td[data-k=symbol],td[data-k=reason],
td[data-k=sector],td[data-k=flags],th[data-k=symbol],th[data-k=reason],th[data-k=sector],th[data-k=flags],
.small td:first-child,.small th:first-child,.trend td:nth-child(2),.trend th:nth-child(2){text-align:left}
.intro{margin:12px 0}.verdict+.verdict{margin-top:8px}div.verdict{margin-bottom:8px}.term{cursor:help;text-decoration:underline dotted}.tip{display:none;color:var(--muted)}
.term:hover .tip,.term:focus .tip{display:inline}td[data-k=reason]{min-width:180px}
.wide{overflow-x:auto}.small{width:auto}.tabs button{color:var(--ink);font-size:16px;padding:8px 18px;border:1px solid var(--line);
background:var(--panel);border-radius:6px 6px 0 0}.tabs button[aria-selected=true]{background:var(--accent-soft);color:var(--link);font-weight:600}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0;align-items:center}.controls select,.controls input,
.controls button{font-size:14px;padding:3px}.flag{display:inline-block;margin:0 4px 3px 0}.flag summary{cursor:pointer;
background:var(--bad-soft);color:var(--bad);border-radius:4px;padding:1px 6px;list-style:none}.flag[open]{display:block;
max-width:260px}.chips{display:flex;flex-wrap:wrap;gap:6px;list-style:none;padding:0}.chips li{border:1px solid var(--line);
border-radius:14px;padding:3px 10px}dt{font-weight:600}dd{margin:0 0 6px}tr[hidden]{display:none!important}
@media (max-width:800px){body{padding:8px}thead{position:absolute;left:-9999px}.small thead{position:static}
table:not(.small),table:not(.small) tbody,table:not(.small) tr,table:not(.small) td{display:block;width:100%}
table:not(.small) tr{border:1px solid var(--line);border-radius:8px;margin:0 0 10px;padding:4px 8px;display:grid;
grid-template-columns:1fr 1fr;column-gap:12px}table:not(.small) td{display:flex;justify-content:space-between;gap:6px;
border:0;padding:3px 0;min-width:0!important;text-align:right}td::before{content:attr(data-l);color:var(--muted);
text-align:left}.small td::before{content:none}td[data-k=reason],td[data-k=flags],td[data-k=sector]{grid-column:1/-1}
.tap{display:block}table:not(.small) tr:not(.open) td:not([data-k=rank]):not([data-k=symbol]):not([data-k=score]):not(
[data-k=weight]):not([data-k=flags]):not([data-k=mom_12]):not([data-k=vol]){display:none}
}"""
JS = """
const show = id => {
  for (const x of document.querySelectorAll('.tabs button')) x.setAttribute('aria-selected', x.dataset.tab === id);
  for (const s of document.querySelectorAll('section')) s.hidden = s.id !== id;
};
for (const b of document.querySelectorAll('.tabs button')) b.onclick = () => {
  show(b.dataset.tab);
  history.replaceState(null, '', '#' + b.dataset.tab);
};
if (document.getElementById(location.hash.slice(1))?.tagName === 'SECTION') show(location.hash.slice(1));
for (const r of document.querySelectorAll('section table:not(.small) tbody tr')) {
  r.onclick = e => { if (!e.target.closest('details')) r.classList.toggle('open'); };
  r.onkeydown = e => { if (e.key === 'Enter' && e.target === r) r.classList.toggle('open'); };
}
for (const s of document.querySelectorAll('section')) {
  const body = s.querySelector('table:not(.small) tbody');
  if (!body) continue;
  const q = c => s.querySelector(c);
  let asc = true;
  const filter = () => {
    const text = q('.f-text').value.trim().toUpperCase(), sector = q('.f-sector') ? q('.f-sector').value : '';
    for (const r of body.rows) r.hidden =
      !r.querySelector('[data-k=symbol]').textContent.toUpperCase().includes(text) ||
      (sector && r.dataset.sector !== sector) || (q('.f-held').checked && r.dataset.held !== '1') ||
      (q('.f-clean').checked && r.dataset.flags !== '0');
    q('.none').hidden = [...body.rows].some(r => !r.hidden);
  };
  const sort = () => {
    const k = q('.f-sort').value, val = r => r.querySelector(`[data-k=${k}]`).dataset.v;
    const rows = [...body.rows].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x === '' || y === '') return (x === '') - (y === '');
      const d = isNaN(x) || isNaN(y) ? x.localeCompare(y) : x - y;
      return asc ? d : -d;
    });
    body.append(...rows);
    q('.f-dir').textContent = asc ? 'tăng dần' : 'giảm dần';
  };
  for (const c of ['.f-text', '.f-sector', '.f-held', '.f-clean']) if (q(c)) q(c).oninput = filter;
  q('.f-sort').onchange = sort;
  q('.f-dir').onclick = () => { asc = !asc; sort(); };
  for (const th of s.querySelectorAll('table:not(.small) th')) th.onclick = () => {
    if (th.dataset.k === 'reason') return;
    asc = q('.f-sort').value === th.dataset.k ? !asc : th.dataset.k === 'rank' || th.dataset.k === 'symbol';
    q('.f-sort').value = th.dataset.k;
    sort();
  };
}
"""


def render(tabs, path=OUT):
    buttons = "".join(f"<button type='button' data-tab='{m}' aria-selected='{str(i == 0).lower()}'>{MARKETS[m]}"
                      "</button>" for i, m in enumerate(tabs))
    sections = "".join(f"<section id='{m}'{'' if i == 0 else ' hidden'}>{html}</section>"
                       for i, (m, html) in enumerate(tabs.items()))
    css, js = (CSS + live.CSS, JS + live.JS) if "class='live'" in sections else (CSS, JS)
    path.parent.mkdir(parents=True, exist_ok=True)
    english.save(path, style.vi("<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width,initial-scale=1'><title>Giá và theo dõi</title>{style.HEAD}<style>{css}</style></head><body>"
        f"{style.nav('watchlist.html')}<h1>Giá và theo dõi</h1><p class='warn'><b>Đây không phải khuyến nghị mua bán.</b> Kết quả mô phỏng và "
        "số liệu quá khứ; điểm do code tính. Dữ liệu thiếu các mã đã rời sàn (xem data_quality.md) nên backtest đẹp "
        f"hơn thực tế.</p><div class='tabs' role='tablist'>{buttons}</div>{sections}<script>{js}</script></body></html>"))
    return path


def run(args=None):
    tabs, stopped = {}, False
    plan = decision.compute()
    for market in strategy.MARKETS:
        state = check.portfolio(market)
        tabs[market] = tab_html(market, state, plan["weights"] if market == "stocks" else None)
        stopped |= state["stop"]
        for a in state["alerts"]:
            print(f"{market}: {a.kind}: {a.message}")
    print(f"Watchlist: {render(tabs)}")
    print(f"Mua gì: {decision.build(d=plan)}")
    return 2 if stopped else 0
