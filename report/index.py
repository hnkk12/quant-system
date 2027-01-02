"""report/index.html: trang mở đầu, trả lời ngắn câu 'hệ thống có hơn mua rồi giữ không'.

Chỉ đọc kết quả đã lưu (không tính lại, không chạy holdout): report/holdout.csv, đường vốn của lần chạy holdout
đã ghi sổ, và bảng trước holdout của `run.py models`.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from data.config import ROOT, data_dir, load_config

from . import english, holdout, style

# mỗi thị trường: (tên, phương án của hệ thống, mốc "mua rồi giữ", tên ngắn hai đường)
GROUPS = {
    "stocks": ("Cổ phiếu Mỹ", "ridge_optimize", "sp500", "Hệ thống chọn mã", "Mua rồi giữ S&P 500"),
    "crypto": ("Crypto", "C2", "btc", "Hệ thống lọc BTC + ETH", "Mua rồi giữ BTC"),
    "mixed": ("Phối hợp", "P2", "6040", "Hệ thống ghép hai phần", "Mốc 60% S&P 500, 40% tiền"),
}
EXTRA = {"stocks": ("formula_equal", "Công thức gốc (không được chọn)")}
CSS = """p,li,.answer,dd{max-width:820px}.answer{border:1px solid var(--line);border-radius:10px;padding:2px 14px;margin:10px 0}
.answer h3{margin:10px 0 2px}.answer p{margin:6px 0 10px}td,th{padding:5px 7px}th:first-child,td:first-child{
min-width:118px}tr.ref td{color:var(--muted)}.pages li{margin-bottom:6px}"""


def _pct(v, sign=True):
    text = f"{v:+.1%}" if sign else f"{abs(v):.1%}"
    return text.replace(".", ",")


def _num(v):
    return f"{v:+.2f}".replace(".", ",")


def load():
    """(bảng holdout theo id, đường vốn holdout, bảng trước holdout theo id)."""
    csv = ROOT / "report" / "holdout.csv"
    if not csv.exists():
        raise FileNotFoundError(f"Chưa có {csv}: holdout chưa chạy hoặc chưa merge kết quả.")
    after = pd.read_csv(csv, dtype={"id": str}).set_index("id")
    folder = holdout.last_run()[0]
    equity = pd.read_csv(folder / "equity.csv", index_col="date", parse_dates=True)
    results = data_dir() / "processed" / "results"
    before = []
    for group in GROUPS:
        path = results / f"f0_{group}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}: chạy `run.py models` trước.")
        before.append(pd.read_csv(path, dtype={"name": str}).set_index("name"))
    return after, equity, dict(zip(GROUPS, before))


def answers(after, before):
    s, sb = after.loc["ridge_optimize"], after.loc["sp500"]
    c, cb = after.loc["C2"], after.loc["btc"]
    m, mb = after.loc["P2"], after.loc["6040"]
    old = before["crypto"]
    cards = [
        ("Cổ phiếu Mỹ: không hơn.",
         f"Trong 24 tháng kiểm cuối, hệ thống lãi {_pct(s.total_return)}, còn mua rồi giữ S&amp;P 500 lãi "
         f"{_pct(sb.total_return)}.",
         "Muốn đầu tư cổ phiếu Mỹ thì mua cả nhóm công ty lớn rồi giữ hợp lý hơn để mô hình này chọn mã. "
         "Bản chia theo từng cổ phiếu nằm ở trang <a href='phan_bo.html'>Mua gì</a>."),
        ("Crypto: lỗ ít hơn, nhưng chưa chứng minh được là hơn.",
         f"Trong 24 tháng kiểm cuối hệ thống vẫn lỗ {_pct(c.total_return, False)}, còn giữ BTC lỗ "
         f"{_pct(cb.total_return, False)}. Chênh lệch này vẫn có thể do may rủi.",
         f"Đừng bỏ tiền vì nghĩ rằng hệ thống sẽ có lãi. Lọc xu hướng (chỉ giữ coin khi giá trên trung bình 200 "
         f"ngày, còn lại để tiền mặt) từng giúp bớt lỗ, nhưng trong quá khứ vẫn có lúc mất "
         f"{_pct(old.loc['C2', 'max_drawdown'], False)} từ đỉnh, đổi ngày cân trong tuần thì tới 73%. Chỉ dùng số "
         "tiền chấp nhận mất được."),
        ("Ghép cổ phiếu với crypto: không hơn.",
         f"Hệ thống lãi {_pct(m.total_return)}, mốc 60% S&amp;P 500 và 40% tiền mặt lãi {_pct(mb.total_return)}.",
         "Giữ cách đơn giản: một phần S&amp;P 500, phần còn lại để tiền mặt."),
    ]
    return "".join(f"<div class='answer'><h3>{title}</h3><p>{fact}</p><p><b>Nên làm:</b> {action}</p></div>"
                   for title, fact, action in cards)


def table(after, before):
    head = ("<thead><tr><th>Cách làm</th><th>Trước đó: lãi mỗi năm</th><th>Trước đó: giảm sâu nhất</th>"
            "<th>Kiểm cuối: lãi cả 24 tháng</th><th>Kiểm cuối: giảm sâu nhất</th></tr></thead>")
    body = []
    for group, (name, mine, bench, mine_label, bench_label) in GROUPS.items():
        body.append(f"<tr><th colspan='5'>{name}</th></tr>")
        rows = [(mine, mine_label, ""), (bench, bench_label, "")]
        if group in EXTRA:
            rows.append((*EXTRA[group], " class='ref'"))
        for key, text, cls in rows:
            b, a = before[group].loc[key], after.loc[key]
            body.append(f"<tr{cls}><td>{text}</td><td>{_pct(b['cagr'])}</td><td>{_pct(b['max_drawdown'], False)}</td>"
                        f"<td>{_pct(a['total_return'])}</td><td>{_pct(a['max_drawdown'], False)}</td></tr>")
    return (f"<div class='wide'><table>{head}<tbody>{''.join(body)}</tbody></table></div>"
            "<p class='note'>\"Trước đó\" là mô phỏng trên quá khứ: cổ phiếu và phối hợp 2020-2024, crypto từ 05/2018 "
            "đến 2024. \"Kiểm cuối\" là 12/2024 đến 12/2026. \"Giảm sâu nhất\" là mức mất lớn nhất tính từ đỉnh. "
            "Số đã trừ phí mua bán, chưa trừ thuế. Số \"trước đó\" của phần phối hợp cao bất thường vì đó là giai đoạn "
            "crypto rất thuận và hai phần được chọn sau khi đã nhìn kết quả.</p>")


def charts(equity):
    out = []
    for group, (name, mine, bench, mine_label, bench_label) in GROUPS.items():
        lines = [(mine, mine_label, {"color": "#257de0", "width": 2}),
                 (bench, bench_label, {"color": "#888888", "width": 2, "dash": "dash"})]
        if group in EXTRA:
            lines.append((*EXTRA[group], {"color": "#f47230", "width": 2}))
        fig = go.Figure()
        for key, text, line in lines:
            e = equity[key].dropna()
            fig.add_scatter(x=e.index, y=e.round(0).to_numpy(), name=text, line=line,
                            hovertemplate="%{y:,.0f} USD")
        fig.update_layout(template="plotly_white", hovermode="x unified", height=330, separators=",.",
                          legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                          margin={"l": 48, "r": 8, "t": 70, "b": 30})
        fig.update_xaxes(tickformat="%m/%y", nticks=6, fixedrange=True)
        fig.update_yaxes(fixedrange=True, tickformat=",.0f")
        out.append(f"<h3>{name}: 10.000 USD thành bao nhiêu</h3>"
                   + fig.to_html(full_html=False, include_plotlyjs=False,
                                 config={"responsive": True, "displayModeBar": False}))
    return ("".join(out) + "<p class='note'>Đường gần như thẳng là lúc hệ thống đứng ngoài, giữ tiền mặt. "
            "Chạm hoặc rê chuột vào biểu đồ để xem số từng ngày; bảng phía trên là bản chữ của biểu đồ.</p>")


def formula_section(after, before):
    f, b = after.loc["formula_equal"], after.loc["sp500"]
    old, old_b = before["stocks"].loc["formula_equal"], before["stocks"].loc["sp500"]
    return (
        "<h2>Sao không chọn công thức gốc, dù nó lãi nhiều nhất lúc kiểm cuối?</h2>"
        f"<p>Công thức gốc lãi {_pct(f.total_return)} trong 24 tháng cuối, cao hơn S&amp;P 500 "
        f"({_pct(b.total_return)}). Vẫn không chọn nó, vì ba lẽ:</p><ul>"
        f"<li><b>Trước đó nó thua rõ.</b> Giai đoạn 2020-2024 nó lãi {_pct(old.cagr, False)} mỗi năm, S&amp;P 500 lãi "
        f"{_pct(old_b.cagr, False)}. Lúc phải quyết định, không ai có lý do để tin nó.</li>"
        "<li><b>24 tháng cuối giống một bài thi.</b> Cách làm phải được chốt trước khi mở đề. Xem điểm rồi mới chọn "
        "bài nào đem nộp thì điểm đó không còn đo được gì.</li>"
        f"<li><b>Có thể chỉ là may.</b> Tính cả sai số, chênh lệch so với S&amp;P 500 (đo bằng Sharpe, tức lãi trên "
        f"mỗi phần rủi ro) nằm đâu đó từ {_num(f.diff_low)} đến {_num(f.diff_high)}: có thể hơn, cũng có thể kém.</li>"
        "</ul><p>Muốn biết nó có giỏi thật không thì theo dõi tiếp bằng giao dịch giả lập, chưa dùng tiền thật.</p>")


LIMITS = (
    "<h2>Những điều các con số này chưa nói được</h2><ul>"
    "<li><b>Thiếu giá một số công ty đã rời sàn</b>, thường là công ty làm ăn kém hoặc bị mua lại. Năm 2020 thiếu "
    "gần 9% dữ liệu, các năm trước thiếu nhiều hơn, 2025-2026 thiếu 1-3%. Vì vậy kết quả của cách tự chọn mã có thể "
    "đẹp hơn thực tế.</li>"
    "<li><b>24 tháng là ngắn.</b> Vài tháng may hay rủi đủ đổi thứ hạng.</li>"
    "<li><b>Chưa tính thuế.</b> Cách nào mua bán nhiều sẽ chịu thiệt hơn con số ở đây nếu lãi bị đánh thuế.</li>"
    "<li><b>Mỗi loại giá chỉ lấy từ một nguồn</b> (cổ phiếu: Yahoo; crypto: Binance), chưa đối chiếu nguồn thứ hai."
    "</li><li><b>Đã thử nhiều cách</b> ({trials} bản ở mọi vòng, ghi trong experiments.csv), nên cách đẹp nhất trên quá khứ dễ đẹp nhờ may.</li></ul>")


TRIED = ("<h2>Sau đó đã thử thêm gì?</h2><p>Đã thử thêm nhiều ý tưởng khác trên nhiều loại tài sản. Không bản nào "
         "giữ được phần hơn khi đem thử trên quãng thời gian mới. Xem <a href='thu_nghiem.html'>Đã thử gì</a>.</p>")


def watchlist_note():
    """Trang theo dõi theo active_model; báo rõ khi đó không phải bản đã đem kiểm cuối."""
    active = load_config("strategy")["active_model"]["stocks"]
    tested = next(p for p in load_config("strategy")["holdout"]["plans"] if p["id"] == GROUPS["stocks"][1])
    if all(active.get(k) == tested.get(k) for k in ("model", "method")):
        return ""
    return " <b>Lưu ý:</b> phần cổ phiếu ở trang này dùng một mô hình khác bản đã đem kiểm cuối."


def page_list(out_dir):
    items = []
    for name, title, why in (p for p in style.PAGES if p[0] != "index.html"):
        missing = "" if (Path(out_dir) / name).exists() else " <span class='note'>(chưa tạo trên máy này)</span>"
        note = watchlist_note() if name == "watchlist.html" else ""
        items.append(f"<li><a href='{name}'>{title}</a>: {why}{note}{missing}</li>")
    return f"<h2>Xem thêm</h2><ul class='pages'>{''.join(items)}</ul>"


def build(out_dir=ROOT / "report"):
    after, equity, before = load()
    body = ("<p class='verdict'><b>Trang này trả lời: có nên tin hệ thống chọn mã không?</b> Câu trả lời là không, nên trang <a href='phan_bo.html'>Mua gì</a> không dùng điểm dự đoán để chọn mã; nó chỉ dùng những phần đã đạt ở <a href='phuong_phap.html'>Phương pháp mới</a>.</p>"
            "<p><b>Ngắn gọn: hệ thống chưa chứng minh được là hơn cách \"mua rồi giữ\".</b></p>"
            "<p class='warn'><b>Đây không phải khuyến nghị mua bán.</b> Mọi con số là mô phỏng trên quá khứ, không báo "
            "trước tương lai.</p>"
            + answers(after, before) + "<h2>Số liệu trước và trong lúc kiểm cuối</h2>"
            "<p>24 tháng gần nhất được cất riêng, không ai xem cho tới khi đã chốt cách làm. Đó là lần kiểm cuối.</p>"
            + table(after, before) + charts(equity) + formula_section(after, before) + TRIED + LIMITS.format(trials=style.total_trials()) + page_list(out_dir))
    path = Path(out_dir) / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    english.save(path, style.document("Hệ thống này có hơn mua rồi giữ không?", body, "index.html", CSS,
                                   style.plotly(path.parent)))
    return path
