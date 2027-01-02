"""report/thu_nghiem.html: "Đã thử gì". Chỉ đọc CSV đã lưu trong report/, không tính lại."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from data.config import ROOT

from . import english, style

PAGE = "thu_nghiem.html"
# (mã file cửa 1, file cửa 2, tên ngắn, ý tưởng bằng lời thường, mốc, lúc tìm, lúc kiểm)
FAMILIES = [
    ("B", "quant_Q2", "Theo xu hướng", "Giữ loại tài sản đang tăng, bỏ loại đang giảm (quỹ cổ phiếu, trái phiếu, vàng...)",
     "60% cổ phiếu, 40% trái phiếu", "trước 2015", "2015-2019"),
    ("C", "quant_Q2", "Chia đều rủi ro", "Chia tiền để mỗi loại tài sản gánh phần rủi ro như nhau",
     "60% cổ phiếu, 40% trái phiếu", "trước 2015", "2015-2019"),
    ("D", "quant_Q2", "Crypto theo xu hướng", "Giữ các đồng tiền mã hóa đang trong xu hướng tăng",
     "chỉ giữ BTC", "trước 2022", "2022-2024"),
    ("E", "quant_Q2", "Máy học chọn tài sản", "Cho máy học đoán loại tài sản nào sẽ lên",
     "60% cổ phiếu, 40% trái phiếu", "trước 2015", "2015-2019"),
    ("G", "quant_Q2_G", "Cổ phiếu có đặc điểm tốt", "Mua rổ cổ phiếu giá rẻ, lãi cao, đầu tư thận trọng, đang tăng",
     "S&P 500 hoặc 60/40", "trước 2015", "2015-2019"),
    ("H", "quant_Q2_H", "Thu phí hợp đồng crypto",
     "Mua coin và bán khống hợp đồng cùng số lượng để thu phí, không đoán giá", "gửi tiết kiệm", "2020-2021",
     "2022-2024"),
    ("I", "quant_Q2_I", "Sau công bố lợi nhuận", "Mua cổ phiếu vừa công bố lợi nhuận được thị trường đón nhận tốt",
     "S&P 500 và chia đều mọi mã", "2007-2015", "2016-2019"),
]
# Bản có số lúc tìm không dùng được (không có cổ phiếu nào đủ số liệu trước giữa 2010)
BROKEN = {"I2-f0188161a9"}
# Kiểm lại độc lập trên thị trường Mỹ 1929-2016 (DECISIONS D32), không có trong CSV nên ghi ở đây
LONG = [("Lãi mỗi năm", "8,3%", "8,7%"), ("Giảm sâu nhất, 1929-2016", "70%", "84%"),
        ("Giảm sâu nhất, từ 1946", "43,5%", "54,6%"), ("Sharpe", "0,44", "0,40")]
CSS = """body{max-width:900px}td,th{padding:5px 8px}td{vertical-align:top}td:first-child{min-width:130px;max-width:300px}
@media(max-width:600px){.fam thead{display:none}.fam,.fam tbody,.fam tr,.fam td{display:block;width:100%}
.fam tr{border:1px solid var(--line);border-radius:10px;padding:6px 10px;margin:0 0 10px}
.fam td{border:0;padding:3px 0;text-align:left;white-space:normal;position:static;max-width:none}
.fam td[data-label]::before{content:attr(data-label) ": ";font-weight:600}}"""


def _num(v):
    return f"{v:.2f}".replace(".", ",")


def _pct(v):
    return f"{v:.1%}".replace(".", ",")


def _bench(row):
    """Sharpe của mốc: gửi tiết kiệm là 0; họ có hai mốc thì lấy mốc cao hơn (phải hơn cả hai)."""
    values = [row[c] for c in ("bench_sharpe", "vu_tru_bench_sharpe") if c in row and pd.notna(row[c])]
    return max(values) if values else 0.0


def load(folder=ROOT / "report"):
    """(bảng họ, bảng từng bản đã đem kiểm, bảng vòng chọn cổ phiếu)."""
    folder = Path(folder)

    def read(name):
        path = folder / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}: kết quả chưa được lưu hoặc chưa merge.")
        return pd.read_csv(path)

    families, versions = [], []
    for code, checked, short, idea, bench, find_time, check_time in FAMILIES:
        found = read(f"quant_q1_{code}").set_index("name")
        after = read(checked)
        if "family" in after:
            after = after[after["family"] == code]
        rows = []
        for i, (_, a) in enumerate(after.iterrows(), 1):
            f = found.loc[a["name"]]
            rows.append({"family": short, "label": f"{short} {i}", "find": f["sharpe"], "find_bench": _bench(f),
                         "check": a["sharpe"], "check_bench": _bench(a), "broken": a["name"] in BROKEN,
                         "passed": a["verdict"] != "trượt"})
        versions += rows
        families.append({"name": short, "idea": idea, "bench": bench, "tried": len(found), "find_time": find_time,
                         "check_time": check_time, "rows": rows})
    return families, pd.DataFrame(versions), read("v2").set_index("name")


def family_table(families):
    head = ("<thead><tr><th>Ý tưởng</th><th>Số bản đã thử</th><th>Sharpe lúc tìm (mốc)</th>"
            "<th>Sharpe lúc kiểm (mốc)</th><th>Kết quả</th></tr></thead>")
    body = []
    for f in families:
        def cell(key, period):
            values = "; ".join(_num(r[key]) + ("*" if key == "find" and r["broken"] else "") for r in f["rows"])
            marks = [_num(r[f"{key}_bench"]) for r in f["rows"]]
            marks = marks[:1] if len(set(marks)) == 1 else marks  # nhiều mốc: cùng thứ tự với các bản
            label = "Sharpe lúc tìm" if key == "find" else "Sharpe lúc kiểm"
            return (f"<td data-label='{label}'>{values}<br>"
                    f"<span class='note'>mốc {'; '.join(marks)}, {period}</span></td>")

        ok = sum(r["passed"] for r in f["rows"])
        result = f"{ok}/{len(f['rows'])} bản qua" if ok else "Không bản nào qua"
        body.append(f"<tr><td><b>{f['name']}</b><br>{f['idea']}<br><span class='note'>Mốc: {f['bench']}</span></td>"
                    f"<td data-label='Số bản đã thử'>{f['tried']}</td>{cell('find', f['find_time'])}{cell('check', f['check_time'])}"
                    f"<td data-label='Kết quả'>{result}</td></tr>")
    return f"<table class='fam'>{head}<tbody>{''.join(body)}</tbody></table>"


def chart(versions):
    """Mỗi bản một hàng: hơn mốc bao nhiêu Sharpe lúc tìm (vòng rỗng) và lúc kiểm (chấm đặc)."""
    v = versions.assign(a=versions["find"] - versions["find_bench"], b=versions["check"] - versions["check_bench"])
    v.loc[v["broken"], "a"] = float("nan")
    fig = go.Figure()
    for _, r in v.dropna(subset=["a"]).iterrows():
        fig.add_scatter(x=[r["a"], r["b"]], y=[r["label"]] * 2, mode="lines", line={"color": "#999999", "width": 2},
                        hoverinfo="skip", showlegend=False)
    for column, name, marker in (("a", "Lúc tìm", {"symbol": "circle-open", "color": "#888888", "size": 11,
                                                   "line": {"width": 2}}),
                                 ("b", "Lúc kiểm", {"color": "#257de0", "size": 11})):
        fig.add_scatter(x=v[column].round(2), y=v["label"], mode="markers", name=name, marker=marker,
                        hovertemplate="%{y}: %{x:.2f}<extra>" + name + "</extra>")
    fig.add_vline(x=0, line={"color": "#888888", "width": 1.5, "dash": "dash"})
    fig.update_layout(template="plotly_white", height=130 + 28 * len(v), separators=",.",
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
                      margin={"l": 8, "r": 8, "t": 40, "b": 45})
    fig.update_xaxes(title={"text": "Hơn mốc (bên phải vạch là hơn)", "font": {"size": 12}}, fixedrange=True)
    fig.update_yaxes(categoryorder="array", categoryarray=v["label"].tolist()[::-1], automargin=True,
                     fixedrange=True, tickfont={"size": 11})
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"responsive": True, "displayModeBar": False})


def volatility_section(picks):
    """Cách duy nhất qua luật của vòng chọn cổ phiếu: giảm cổ phiếu khi biến động cao."""
    mine, bench = picks.loc["V5"], picks.loc["sp500"]
    others = picks.index[~picks.index.str.contains("khong_moi") & ~picks.index.isin(["sp500", "V5"])]

    def table(head, rows):
        body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
        return (f"<div class='wide'><table><thead><tr><th>{head}</th><th>Giảm cổ phiếu khi biến động</th>"
                f"<th>Giữ nguyên thị trường</th></tr></thead><tbody>{body}</tbody></table></div>")

    recent = [("Lãi mỗi năm", _pct(mine["cagr"]), _pct(bench["cagr"])),
              ("Giảm sâu nhất", _pct(mine["max_drawdown"]), _pct(bench["max_drawdown"])),
              ("Sharpe", _num(mine["sharpe"]), _num(bench["sharpe"]))]
    return (
        "<h2>Giảm cổ phiếu khi thị trường dao động mạnh</h2>"
        f"<p>Vòng chọn cổ phiếu thử {len(others) + 1} cách. {len(others)} cách chọn mã đều không đạt, kể cả khi thêm dữ "
        "liệu mới. Cách còn lại không chọn mã: giữ S&amp;P 500, nhưng bớt cổ phiếu khi giá đang dao động mạnh. "
        "Nó đạt luật đã đặt trước cho vòng đó.</p>"
        "<h3>Giai đoạn 2017-2024</h3>" + table("Số đo", recent)
        + "<p>Sau đó thử lại trên thị trường Mỹ từ 1929 đến 2016, đoạn nó chưa từng thấy, giữ nguyên cách làm.</p>"
        "<h3>Giai đoạn 1929-2016</h3>" + table("Số đo", LONG)
        + "<p>Nó bớt được những đợt giảm sâu, nhưng lãi mỗi năm thấp hơn một chút. Phần hơn về Sharpe nhỏ và có thể "
        "do may rủi. Nó kém thị trường trong 1929-1945, chỉ hơn ở 41% số quãng 3 năm (cần 65%), và nếu mua bán chậm "
        "5 phiên thì mất lợi thế. <b>Đây là cách giảm rủi ro, không phải cách tăng lãi, và không được gọi là ổn "
        "định.</b></p>")


def build(out_dir=ROOT / "report", data_folder=ROOT / "report"):
    families, versions, picks = load(data_folder)
    tried, checked = sum(f["tried"] for f in families), len(versions)
    passed = int(versions["passed"].sum())
    body = (
        f"<div class='verdict'><p><b>Kết luận: dừng tìm mô hình.</b> Đã thử {tried} bản thuộc {len(families)} ý tưởng, "
        f"chốt {checked} bản rồi đem thử trên quãng thời gian chưa dùng tới: {passed} bản qua. Không bản nào đáng gọi "
        "là ổn định. Lựa chọn hợp lý vẫn là giữ S&amp;P 500, hoặc 60% cổ phiếu và 40% trái phiếu.</p></div>"
        f"<p class='note'>{tried} bản này là riêng chương trình 7 ý tưởng; cộng mọi vòng khác, sổ ghi {style.total_trials()} bản. Mốc ở đây dùng 40% "
        "trái phiếu; mốc phối hợp ở trang Tóm tắt dùng 40% tiền mặt, nên hai con số 60/40 khác nhau.</p>"
        "<p class='warn'><b>Đây không phải khuyến nghị mua bán.</b> Mọi con số là mô phỏng trên quá khứ.</p>"
        "<h2>Cách đọc</h2><p>Mỗi ý tưởng được thử nhiều bản trên quãng quá khứ đầu (<b>lúc tìm</b>). Bản tốt nhất được "
        "khóa lại, rồi chạy đúng một lần trên quãng sau (<b>lúc kiểm</b>). Bảng dưới ghi số của các bản đã khóa. <b>Sharpe</b> là lãi trên mỗi phần rủi ro, "
        "càng cao càng tốt. <b>Mốc</b> là cách đơn giản để so. Muốn qua, bản đó phải hơn mốc ở lúc kiểm và còn đạt "
        "thêm vài phép thử khác.</p>"
        "<h2>Từng ý tưởng</h2>" + family_table(families)
        + "<p class='note'>* Số này không dùng được: trước giữa 2010 bản đó thiếu số liệu nên chỉ giữ tiền mặt, "
          "tránh được đợt sập 2008. Dữ liệu cổ phiếu còn thiếu một số công ty đã rời sàn. Với phí hợp đồng crypto, "
          "rủi ro sàn sập làm mất toàn bộ vốn gửi trên sàn không nằm trong các con số.</p>"
          "<h2>Lúc tìm so với lúc kiểm</h2><p>Vòng rỗng là lúc tìm, chấm xanh là lúc kiểm. Đa số chấm xanh nằm bên trái "
          "vạch mốc: phần hơn lúc tìm không giữ được. Hàng cuối không có vòng rỗng vì số lúc tìm của bản đó không dùng được.</p>" + chart(versions) + volatility_section(picks)
        + "<h2>Khi nào mở lại</h2><p>Chỉ khi có nguồn dữ liệu thật sự mới, hoặc đã theo dõi giả lập đủ lâu. Tiếp tục "
          "thử trên cùng dữ liệu thì sớm muộn cũng có bản đẹp nhờ may.</p>"
    )
    path = Path(out_dir) / PAGE
    path.parent.mkdir(parents=True, exist_ok=True)
    english.save(path, style.document("Đã thử gì", body, PAGE, CSS, style.plotly(path.parent)))
    return path
