"""report/trung_hoa.html: kết quả vòng M (mô hình rủi ro, gộp tín hiệu, bộ tối ưu, mua/bán khống). Số đọc từ report/lab/m/*."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.config import ROOT
from report import charts, english, style
from report.charts import BLUE, GRAY, GREEN, ORANGE
from report.hang_ngay import SOURCE, bars
from report.lab_page import out, pct, table

PAGE = "trung_hoa.html"
LAB = ROOT / "report" / "lab" / "m"
METHOD = {"C1": "Chia đều mọi tín hiệu", "C2": "Chia đều theo họ", "C3": "Theo lãi quá khứ, co về 0", "C4": "Ridge (Kozak, Nagel, Santosh)",
          "C5": "Hồi quy kiểu WorldQuant (Kakushadze)"}
FAMILY = {"worldquant": "WorldQuant 101", "risk": "Rủi ro thấp", "momentum": "Đà và đảo chiều", "path": "Đường giá", "growth": "Tăng trưởng",
          "quality": "Chất lượng", "volume_price": "Khối lượng và giá", "event": "Sự kiện, nội bộ", "intraday": "Trong ngày, qua đêm",
          "value": "Định giá", "liquidity": "Thanh khoản", "issuance": "Phát hành, đầu tư", "seasonal": "Mùa vụ"}
num = lambda v, d=2: f"{v:.{d}f}"


def interval(x):
    return f"{x['sharpe']:+.2f} ({x['low']:+.2f} tới {x['high']:+.2f})"


def result(folder, k):
    c = pd.read_csv(folder / "duong_lai.csv", index_col=0, parse_dates=True)[["ls", "lo", "core"]]
    t = pd.read_csv(folder / "kiem.csv").iloc[0]
    s = pd.read_csv(folder / "tim.csv").set_index("method").loc[t["method"]]
    path = (1 + c).cumprod() * 10000
    fig = go.Figure(go.Scatter(x=path.index, y=path["ls"], mode="lines", name="Mua/bán khống", line={"color": ORANGE, "width": 2}, hovertemplate="%{y:,.0f} USD"))
    charts.mark(fig, "2018-01-01", "bắt đầu đoạn kiểm", GRAY)
    row = lambda name, r, w: [name, num(r["ic"], 3), pct(r["ls_cagr"]), num(r["ls_sharpe_gross"]), interval(k[w]["LS"]), num(r["ls_sharpe_2x"]), pct(r["ls_dd"], 0)]
    return ("<h2>1. Bản mua/bán khống: đo thẳng tài chọn mã</h2>"
            "<p>Mỗi tuần mua khoảng 80 mã điểm cao, bán khống khoảng 80 mã điểm thấp, tiền hai bên bằng nhau và cân cả ngành lẫn độ nhạy thị trường. "
            "Thị trường lên hay xuống không còn quan trọng, lãi chỉ đến từ chọn đúng mã. Lãi dưới đây là phần hơn lãi tiền gửi, đã trừ phí.</p>"
            + charts.html(fig, 320, y={"tickformat": ",.0f"})
            + table(["Giai đoạn", "Độ khớp (IC)", "Lãi/năm", "Sharpe trước phí", "Sharpe sau phí (khoảng 95%)", "Sharpe, phí gấp đôi", "Giảm sâu nhất"],
                    [row("Tìm, 2013-2017", s, "tìm"), row("Kiểm, 2018-2024", t, "kiểm")])
            + out(f"độ khớp dương ở cả hai giai đoạn nhưng quá yếu, chưa tách được khỏi may rủi. Đoạn kiểm lãi {pct(t['ls_cagr'])} một năm, khoảng tin cậy vẫn chứa 0 "
                  f"(xác suất do may {pct(k['kiểm']['LS']['p'], 0)}; sau khi tính là đã thử hai giả thuyết: {pct(k['holm']['H1'], 0)}, cần dưới 5%). Chưa đủ để bỏ tiền."))


def long_only(folder, k):
    c = pd.read_csv(folder / "duong_lai.csv", index_col=0, parse_dates=True)[["ls", "lo", "core"]]
    path = (1 + c).cumprod() * 10000
    t = pd.read_csv(folder / "kiem.csv").iloc[0]
    s = pd.read_csv(folder / "tim.csv").set_index("method").loc[t["method"]]
    row = lambda name, r: [name, pct(r["lo_cagr"]), pct(r["core_cagr"]), num(r["lo_ir"]), f"{r['lo_turnover']:.0f} lần", f"{r['core_turnover']:.1f} lần".replace(".", ",")]
    return ("<h2>2. Bản chỉ mua: nghiêng danh mục 50 công ty lớn theo tín hiệu</h2><p>Bộ tối ưu được lệch tối đa 2 điểm phần trăm mỗi mã, giữ gần nguyên ngành và độ nhạy thị trường.</p>"
            + charts.lines([("Nghiêng theo tín hiệu", path["lo"], GREEN, "solid"), ("50 công ty lớn", path["core"], BLUE, "solid")], hover="%{y:,.0f}",
                           y={"type": "log", "tickvals": [10000, 20000, 40000, 60000]})
            + table(["Giai đoạn", "Lãi/năm, có nghiêng", "Lãi/năm, danh mục gốc", "Phần hơn trên rủi ro lệch", "Quay vòng/năm", "Quay vòng gốc"], [row("Tìm, 2013-2017", s), row("Kiểm, 2018-2024", t)])
            + out("kém danh mục gốc ở cả hai giai đoạn. Mua bán nhiều gấp khoảng 20 lần mà không được gì thêm, nên danh mục 50 công ty lớn giữ nguyên."))


def core_sources(folder):
    p = pd.read_csv(folder / "phan_ra.csv")
    g = p[(p["danh_muc"] == "50 công ty lớn trừ cả rổ") & (p["window"] == "kiểm")].set_index("nguồn")["mỗi năm"].rename(SOURCE)
    total, big = g.sum(), g[g.abs() >= 0.002].sort_values(ascending=False)
    big["Các nguồn nhỏ còn lại"] = g[g.abs() < 0.002].sum()
    return ("<h2>3. Danh mục 50 công ty lớn lãi nhờ đâu</h2>"
            f"<p>So với cả rổ S&amp;P 500, danh mục này hơn {pct(total)} mỗi năm trước phí ở 2018-2024. Mô hình rủi ro tách phần hơn đó theo nguồn:</p>"
            + bars(big, 70 + 34 * len(big), "{:+.1%}", "%{x:.2%}")
            + out(f"phần lớn đến từ việc <b>công ty càng lớn càng lãi</b> trong giai đoạn này ({pct(g['Công ty lớn'], sign=True)} mỗi năm), chọn đúng mã chỉ góp {pct(g['Riêng từng công ty'], sign=True)}. "
                  "Nếu thời của công ty khổng lồ hết thì phần hơn này cũng hết."))


def signals(folder, k):
    t = pd.read_csv(folder / "tin_hieu.csv")
    c = pd.read_csv(folder / "tuong_quan_ho.csv", index_col=0)
    order = [f for f in FAMILY if f in c.index]
    c = c.loc[order, order].rename(index=FAMILY, columns=FAMILY)
    fig = go.Figure(go.Heatmap(z=c.to_numpy(), x=list(c.columns), y=list(c.index), zmin=-1, zmax=1, colorscale=[[0, ORANGE], [0.5, "#e9ebee"], [1, BLUE]],
                               xgap=2, ygap=2, hovertemplate="%{y} và %{x}: %{z:.2f}<extra></extra>", colorbar={"thickness": 10, "len": 0.8}))
    fig.update_yaxes(autorange="reversed")
    dots = go.Figure(go.Scatter(x=t["tìm"], y=t["kiểm"], mode="markers", text=[f"{FAMILY[a]}: {b}" for a, b in zip(t["family"], t["signal"])],
                                marker={"size": 8, "color": BLUE, "opacity": 0.55, "line": {"width": 1, "color": "#fff"}},
                                hovertemplate="%{text}<br>tìm %{x:.2f}, kiểm %{y:.2f}<extra></extra>"))
    n = k["signals"]
    good = ((t["tìm"] > 0) & (t["kiểm"] > 0)).mean()
    return (f"<h2>4. Gộp {n['signals']} tín hiệu yếu</h2><p>Lấy từ tài liệu công bố: 38 công thức của WorldQuant (mỗi cái hai độ trễ), định giá, chất lượng, tăng trưởng, đà giá, rủi ro, "
            "thanh khoản, giao dịch nội bộ, bất ngờ lợi nhuận. Dấu của từng tín hiệu chốt theo tài liệu trước khi chạy.</p>"
            f"<p>Đếm thì {n['signals']}, nhưng nhiều cái nói cùng một chuyện: tính theo mức trùng nhau thì chỉ bằng khoảng <b>{n['effective']:.0f} tín hiệu độc lập</b>. "
            "Quỹ lớn hơn ở chỗ này: họ có dữ liệu mà người khác không có, nên tín hiệu mới thật sự khác nhau.</p>"
            "<h3>Các họ tín hiệu trùng nhau tới đâu</h3><p class='muted'>Xanh: lãi lỗ cùng lúc. Cam: ngược nhau. Xám: không liên quan.</p>"
            + charts.html(fig, 470, hovermode="closest", x={"tickangle": -45, "automargin": True}, y={"automargin": True})
            + "<h3>Tín hiệu tốt lúc tìm có còn tốt lúc kiểm</h3><p class='muted'>Mỗi chấm là một tín hiệu, số là Sharpe trước phí.</p>"
            + charts.html(dots, 380, hovermode="closest", x={"title": "Lúc tìm, 2013-2017"}, y={"title": "Lúc kiểm, 2018-2024"})
            + out(f"có liên hệ nhưng lỏng (tương quan hạng {num(k['ben'])}); {pct(good, 0)} tín hiệu dương ở cả hai giai đoạn. Chọn riêng vài tín hiệu đẹp nhất trong quá khứ là cách dễ thua, nên mới phải gộp."))


def methods(folder):
    t = pd.read_csv(folder / "tim.csv").set_index("method")
    rows = [[METHOD[m], num(r["ic"], 3), num(r["ls_sharpe_gross"]), num(r["ls_sharpe"]), f"{r['ls_turnover']:.0f} lần", pct(r["ls_cost"])] for m, r in t.iterrows()]
    fake = pd.read_csv(folder / "phep_thu_gia.csv").groupby(["world", "method"])["ic"].mean().unstack(0)
    chain = pd.read_csv(folder / "day_chuyen.csv")
    fig = go.Figure(go.Scatter(x=chain["ic_tuan"], y=chain["sharpe"], mode="lines+markers", line={"color": BLUE, "width": 2}, marker={"size": 9},
                               hovertemplate="lợi thế cài %{x:.2f}: Sharpe %{y:.2f}<extra></extra>"))
    return ("<h2>5. Năm cách gộp và phép thử giả</h2>"
            + table(["Cách gộp (đoạn tìm)", "Độ khớp (IC)", "Sharpe trước phí", "Sharpe sau phí", "Quay vòng/năm", "Phí mỗi năm"], rows)
            + "<p>Không cách nào có lãi sau phí ở đoạn tìm. Bản ít xấu nhất được khóa rồi mới mở đoạn kiểm (hai lượt, xem phần giới hạn).</p>"
            "<h3>Máy có hỏng không: cài lợi thế biết trước rồi xem có bắt được</h3>"
            + charts.html(fig, 300, hovermode="closest", x={"title": "Lợi thế cài vào mỗi tuần"}, y={"title": "Sharpe sau phí"})
            + out(f"máy chạy đúng. Dữ liệu xáo ngẫu nhiên thì không cách nào thấy lợi thế giả (độ khớp cao nhất {num(fake['xáo'].max(), 4)}); cài lợi thế thì cả năm cách đều thấy ({num(fake['cài'].min(), 3)} tới {num(fake['cài'].max(), 3)}). "
                  "Biểu đồ dựng từ một lần mô phỏng mỗi mức, dùng để xem chiều hướng chứ không phải con số chính xác."))


def risk_model(folder):
    t = pd.read_csv(folder / "rui_ro.csv")
    t = t[t["window"] == "kiểm"].pivot(index="set", columns="model", values="bias")
    order = ["50 công ty lớn", "mua ngẫu nhiên", "mua/bán khống ngẫu nhiên", "phương sai nhỏ nhất"]
    names = ["50 công ty lớn", "50 mã mua ngẫu nhiên", "Mua/bán khống ngẫu nhiên", "Danh mục đã tối ưu"]
    return ("<h2>6. Mô hình rủi ro có đoán đúng không</h2><p>Dựng theo tài liệu công bố của MSCI Barra: thị trường, 11 ngành, 11 kiểu công ty, còn lại là chuyện riêng từng mã. "
            "Bảng cho biết dao động thật bằng mấy lần dự báo, 1 là vừa đúng, lớn hơn 1 là dự báo thấp hơn thực tế (2018-2024).</p>"
            + table(["Danh mục", "Mô hình nhân tố (đang dùng)", "Ledoit-Wolf (cách cũ)"], [[n, num(t.at[o, "nhân tố"]), num(t.at[o, "Ledoit-Wolf"])] for o, n in zip(order, names)])
            + out("đúng hơn cách cũ ở cả bốn loại trong đoạn này, và khác biệt lớn nhất nằm ở danh mục đã qua bộ tối ưu: cách cũ đoán thấp hơn bốn lần. Ở đoạn 2013-2017, với danh mục chỉ mua thì cách cũ nhỉnh hơn chút."))


def limits():
    return ("<h2>Giới hạn cần biết</h2><ul><li>Danh sách mã đã rời sàn thiếu nhiều ở những năm đầu, nên kết quả trước 2017 kém chắc hơn.</li>"
            "<li>Phí vay bán khống 0,5% một năm là giả định cho công ty lớn; mã khó vay đắt hơn nhiều.</li>"
            "<li>Đoạn 2018-2024 từng được dùng để kiểm ý tưởng khác, nên không còn hoàn toàn mới. Bằng chứng sạch nhất là sổ giả lập ở trang <a href='hang_ngay.html'>Hằng ngày</a>.</li>"
            "<li>Nghiên cứu của Chen và Velikov (2023) thấy các tín hiệu đã công bố, gộp lại, chỉ còn khoảng 0,2% mỗi tháng sau phí. Kết quả ở đây còn thấp hơn.</li>"
            "<li><b>Đoạn kiểm đã mở hai lần.</b> Lượt đầu có lỗi: giá điều chỉnh làm lộ các lần tách cổ phiếu về sau. Sửa xong chạy lại, Sharpe sau phí của bản mua/bán khống giảm từ 0,34 xuống 0,17. Kết luận không đổi. Cả hai lượt đều tính vào số lần đã thử.</li></ul>"
            "<p>Nguồn: <a href='https://www.top1000funds.com/wp-content/uploads/2011/09/USE4_Methodology_Notes_August_2011.pdf'>MSCI Barra USE4</a>, "
            "<a href='https://arxiv.org/pdf/1601.00991'>101 Formulaic Alphas</a>, <a href='https://doi.org/10.48550/arXiv.1603.05937'>How to Combine a Billion Alphas</a>, "
            "<a href='https://www.nber.org/papers/w24070'>Shrinking the Cross-Section</a>, <a href='https://www.aqr.com/insights/research/journal-article/craftsmanship-alpha-an-application-to-style-investing'>AQR Craftsmanship Alpha</a>, "
            "<a href='https://www.nber.org/papers/w15205'>Dynamic Trading</a>, <a href='https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/zeroing-in-on-the-expected-returns-of-anomalies/945133D5A3ECEEAF466AEE91551FD225'>Chen và Velikov</a>.</p>")


def build(out_dir=ROOT / "report", folder=LAB):
    k = json.loads((folder / "KET_LUAN.json").read_text(encoding="utf-8"))
    passed = k["dat"]["H1"] or k["dat"]["H2"]
    head = ("<div class='verdict'><p><b>" + ("Có bản đạt chuẩn." if passed else "Chưa có bằng chứng là mình có tài chọn mã.") + "</b> "
            f"{k['signals']['signals']} tín hiệu yếu gộp lại chưa hơn may rủi rõ ràng, và phí ăn hơn nửa phần lãi ít ỏi. Danh mục 50 công ty lớn giữ nguyên; hai bản mới chỉ chạy giả lập.</p></div>"
            "<p>Trang này làm theo cách quỹ lớn làm: đo rủi ro theo nguồn, gộp nhiều tín hiệu yếu, để bộ tối ưu cân lãi kỳ vọng với phí và rủi ro. Luật thử được chốt trước khi chạy. Hiệu suất dừng trước 24/12/2024.</p>")
    body = [result(folder, k), long_only(folder, k), core_sources(folder), signals(folder, k), methods(folder), risk_model(folder), limits()]
    css = charts.CSS + ".out{background:var(--panel);border-radius:8px;padding:10px 14px}.muted{color:var(--muted)}"
    path = Path(out_dir) / PAGE
    english.save(path, style.document("Gộp hàng trăm tín hiệu yếu: có hơn được không", head + "".join(body), PAGE, css, style.plotly(path.parent)))
    return path
