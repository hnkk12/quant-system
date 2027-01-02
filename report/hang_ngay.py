"""report/hang_ngay.html: ảnh chụp sau mỗi lần `run.py daily`. Mọi số lấy từ systematic.live.compute."""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.config import ROOT
from report import charts, english, style
from report.charts import BLUE, GREEN, ORANGE
from report.lab_page import pct, table
from systematic import live

PAGE = "hang_ngay.html"
COLORS = {"core": BLUE, "lo": GREEN, "ls": ORANGE}
SOURCE = {"thị trường": "Thị trường chung", "ngành": "Ngành", "beta": "Nhạy với thị trường (beta)", "size": "Công ty lớn",
          "nonlinear_size": "Cỡ vừa", "momentum": "Đà tăng", "residual_vol": "Biến động riêng cao", "book_to_price": "Rẻ theo sổ sách",
          "earnings_yield": "Rẻ theo lợi nhuận", "growth": "Tăng trưởng", "leverage": "Nợ cao", "liquidity": "Giao dịch sôi động",
          "dividend_yield": "Cổ tức cao", "chọn mã": "Riêng từng công ty"}


def bars(series, height=300, text="{:.0%}", hover="%{x:.1%}", color=BLUE):
    """Thanh ngang, lớn ở trên, có số cạnh thanh."""
    s = series.iloc[::-1]
    fig = go.Figure(go.Bar(x=s.to_numpy(), y=list(s.index), orientation="h", marker={"color": color, "cornerradius": 4},
                           text=[text.format(v).replace(".", ",") for v in s], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: " + hover + "<extra></extra>"))
    edge = max(abs(s.min()), abs(s.max())) * 0.28
    return charts.html(fig, height, hovermode="closest", x={"visible": False, "range": [min(0, s.min()) - (edge if s.min() < 0 else 0), max(0, s.max()) + edge]},
                       y={"automargin": True})


def books(state, risk):
    rows = []
    for b, name in live.BOOKS.items():
        p, (_, waiting) = state["paths"][b], state["held"][b]
        nav = p["nav"].iloc[-1] if len(p) else 1.0
        rows.append([f"<b>{name}</b>", f"{nav * live.CAPITAL:,.0f} USD".replace(",", "."), pct(nav - 1, 2, True) if len(p) else "chưa có phiên",
                     pct(risk[b]["vol"]), risk[b]["names"], f"{pct(risk[b]['gross'], 0)} / {pct(abs(risk[b]['net']) if abs(risk[b]['net']) < 0.005 else risk[b]['net'], 0)}"])
    body = table(["Sổ giả lập", "10.000 USD thành", "Lãi lỗ", "Dao động dự báo/năm", "Số mã", "Tổng hai phía / phần mua trừ bán"], rows)
    longest = max(len(p) for p in state["paths"].values())
    if longest >= 2:
        body += charts.lines([(live.BOOKS[b], p["nav"] * live.CAPITAL, COLORS[b], "solid") for b, p in state["paths"].items() if len(p)], hover="%{y:,.0f}")
    else:
        body += "<p class='muted'>Đường lãi lỗ hiện ra khi có từ hai phiên trở lên.</p>"
    return ("<h2>Ba sổ giả lập</h2><p>Cả ba bắt đầu từ cùng một ngày với 10.000 USD, đã trừ phí mua bán và phí vay bán khống. "
            "Sổ mua/bán khống không tính lãi tiền gửi. Không sổ nào nối với tài khoản thật.</p>" + body)


def risk_section(risk):
    r = risk["core"]
    split = r["split"].rename(SOURCE)
    small = split[split.abs() < 0.01]
    big = split[split.abs() >= 0.01].sort_values(ascending=False)
    if len(small):
        big["Các nguồn nhỏ còn lại"] = small.sum()
    style_ = r["exposure"][[n for n in SOURCE if n in r["exposure"].index]].rename(SOURCE)
    style_ = style_[style_.abs().sort_values(ascending=False).index][:6]
    top = big.index[0]
    return (f"<h2>Danh mục 50 công ty lớn đang chịu rủi ro gì</h2><p>Dự báo dao động {pct(r['vol'])} một năm. "
            f"<b>{pct(big.iloc[0], 0)}</b> rủi ro đến từ {top[0].lower() + top[1:]}; chuyện riêng của từng công ty chỉ chiếm {pct(split['Riêng từng công ty'], 0)}. "
            "Nghĩa là khi cả thị trường giảm, danh mục này giảm theo, có chọn mã nào cũng vậy.</p>"
            "<h3>Phần rủi ro theo nguồn</h3>" + bars(big, 60 + 34 * len(big))
            + "<h3>Nghiêng về kiểu công ty nào so với cả S&amp;P 500</h3>" + bars(style_, 60 + 34 * len(style_), "{:+.2f}", "%{x:.2f}")
            + "<p class='muted'>0 là giống cả rổ S&amp;P 500 tính theo vốn hóa. 1 là lệch một độ lệch chuẩn.</p>")


def sources(state):
    out = []
    for b, name in live.BOOKS.items():
        p = state["paths"][b]
        parts = p.attrs.get("parts")
        if not len(p) or parts is None:
            continue
        s = parts.rename(SOURCE)
        s = s[s.abs().sort_values(ascending=False).index]
        show = s[:5].copy()
        show["Còn lại"] = s[5:].sum()
        out.append(f"<h3>{name}</h3>" + bars(show, 250, "{:+.2%}", "%{x:.2%}", COLORS[b]))
    if not out:
        return "<h2>Lãi lỗ đến từ đâu</h2><p class='muted'>Có số sau phiên đầu tiên kể từ khi khớp lệnh giả lập.</p>"
    return "<h2>Lãi lỗ đến từ đâu, từ ngày bắt đầu</h2><p>Cộng các thanh lại ra lãi lỗ trước phí.</p>" + "".join(out)


def latest(state):
    t = state["table"]
    day = t["decided"].max()
    get = lambda b: t[(t["book"] == b) & (t["decided"] == t.loc[t["book"] == b, "decided"].max())].set_index("symbol")["weight"].astype(float)
    core, lo, ls = get("core"), get("lo"), get("ls")
    gap = lo.sub(core, fill_value=0).sort_values()
    cell = lambda s: [[f"<b>{escape(k)}</b>", pct(v, 2, True)] for k, v in s.items()]
    pair = lambda a, b, x, y, head='Tỷ trọng': ("<div class='two'>" + f"<div><h4>{a}</h4>{table(['Mã', head], cell(x))}</div>"
                               + f"<div><h4>{b}</h4>{table(['Mã', head], cell(y))}</div></div>")
    full = "".join(f"<details><summary>{live.BOOKS[b]}: đủ {len(w)} mã</summary><p class='all'>"
                   + ", ".join(f"{escape(s)} {pct(v, 2, b == 'ls')}" for s, v in w.sort_values(ascending=False).items()) + "</p></details>"
                   for b, w in (("core", core), ("lo", lo), ("ls", ls)))
    return (f"<h2>Quyết định gần nhất: {day:%d/%m/%Y}</h2><p>Khớp giả lập ở giá đóng cửa phiên kế tiếp. Danh mục chính cân mỗi quý; hai sổ kia cân cuối mỗi tuần. "
            "Hai sổ này <b>chỉ để theo dõi</b>, chưa đạt chuẩn để đề xuất (<a href='trung_hoa.html'>xem vì sao</a>).</p>"
            "<h3>Chỉ mua, nghiêng theo tín hiệu: khác danh mục chính ở đâu</h3>" + pair("Nặng hơn", "Nhẹ hơn", gap[::-1][:8], gap[:8], "Lệch")
            + "<h3>Mua/bán khống trung hòa</h3>" + pair("Mua", "Bán khống", ls.sort_values(ascending=False)[:8], ls.sort_values()[:8]) + full)


def trust(state):
    rows = live.ledger.read(live.TRACK / "ledger.csv") if not state.get("folder") else live.ledger.read(state["folder"] / "ledger.csv")
    seal = rows[-1]["hash"][:16] if rows else "chưa có"
    age = state["ages"]
    limit = {"báo cáo tài chính": 14, "công bố kết quả": 14, "giao dịch nội bộ": 120, "danh sách S&P 500": 120, "vốn hóa": 10}
    lines = [[k, f"{v} ngày", "ổn" if v <= limit[k] else "<b>cũ, nên cập nhật</b>"] for k, v in age.items()]
    return ("<h2>Sổ thành tích có bị sửa không</h2>"
            f"<p><b>Nguyên vẹn.</b> {state['rows']} dòng, mỗi dòng khóa theo dòng trước; sửa một số cũ thì lần chạy sau dừng và báo ngay. Mã khóa hiện tại: <code>{seal}</code>. "
            "Sổ ở thư mục <code>track/</code> chỉ nằm trên máy này, nên người ngoài không tự kiểm được ngày ghi.</p>"
            "<h2>Dữ liệu mới tới đâu</h2>" + table(["Nguồn", "Tuổi", "Tình trạng"], lines))


CSS = charts.CSS + (".two{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}.two h4{margin:6px 0}"
                    ".all{line-height:1.9}.muted{color:var(--muted)}.warn{border-left:3px solid #f47230;padding:4px 12px;background:var(--panel)}"
                    "details{margin:6px 0}summary{cursor:pointer;padding:6px 0}")


def build(state, out_dir=ROOT / "report"):
    model = state["model"]
    held = {}
    for b in live.BOOKS:
        t = state["table"]
        t = t[t["book"] == b]
        t = t[t["decided"] == t["decided"].max()].set_index("symbol")["weight"].astype(float)
        h, waiting = state["held"][b]
        # quyết định chưa khớp: mô tả rủi ro của danh mục sắp vào
        held[b] = t.reindex(state["d"].columns).fillna(0).to_numpy() if waiting is not None or state["decided"] or not np.any(h) else h
    risk = {b: live.risk_of(h, model) for b, h in held.items()}
    days = max(len(p) for p in state["paths"].values())
    head = (f"<div class='verdict'><p><b>Dữ liệu tới hết phiên {state['last']:%d/%m/%Y}.</b> "
            + (f"Sổ giả lập đã chạy {days} phiên." if days else "Sổ giả lập vừa bắt đầu, chưa có phiên nào sau khi khớp.")
            + " Lợi thế rất lớn (Sharpe 1) cũng cần khoảng ba năm mới tách được khỏi may rủi; lợi thế nhỏ như bản mua/bán khống hiện tại thì cần khoảng một trăm năm. Vài tháng đầu lãi hay lỗ đều chưa nói lên gì.</p></div>")
    notes = "".join(f"<p class='warn'>{escape(n)}</p>" for n in state["notes"])
    path = Path(out_dir) / PAGE
    english.save(path, style.document("Hằng ngày: rủi ro và sổ giả lập", head + notes + books(state, risk) + sources(state) + risk_section(risk) + latest(state) + trust(state),
                                   PAGE, CSS, style.plotly(path.parent)))
    return path
