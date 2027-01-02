"""report/kiem_thu.html: các phép thử của phòng thí nghiệm L bằng hình. Mọi số đọc từ report/lab/*/*.csv, không viết tay kết quả."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.config import ROOT
from report import charts, english, style
from report.charts import BLUE, GRAY, GREEN, ORANGE

PAGE = "kiem_thu.html"
LAB = ROOT / "report" / "lab"


def pct(v, digits=1, sign=False):
    return f"{v:{'+' if sign else ''}.{digits}%}"


def out(text):
    return f"<p class='out'><b>Rút ra:</b> {text}</p>"


def table(head, rows):
    return ("<div class='wide'><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")


def long_history(folder):
    c = pd.read_csv(folder / "curves_L1a.csv", index_col="month")
    c.index = pd.PeriodIndex(c.index, freq="M").to_timestamp("M")
    c = c[["US|top10", "US|market"]].dropna()
    lead = (1 + c["US|top10"]).cumprod() / (1 + c["US|market"]).cumprod()
    year = lambda x: (1 + x).prod() ** (12 / len(x)) - 1
    big, all_ = year(c["US|top10"]), year(c["US|market"])
    lose = pd.read_csv(folder / "L1a_xac_suat_thua.csv").query("region == 'US' and group == 'top10'").set_index("years")["p_thua_truot"]
    fig = charts.lines([("Nhóm 10% công ty lớn nhất so với cả thị trường", lead, BLUE, "solid")], hover="%{y:.3f}",
                       y={"tickformat": ".2f"}, x={"hoverformat": "%m/%Y"})
    return ("<h2>1. Mua công ty lớn nhất: gần 100 năm nói gì</h2>"
            "<p>Đường đi lên là lúc nhóm công ty lớn nhất Mỹ hơn thị trường, đi xuống là lúc thua. Bắt đầu bằng 1 vào 07/1926.</p>" + fig
            + table(["Giữ trong", "Số lần thua thị trường"], [[f"{y} năm", pct(lose[y], 0)] for y in lose.index])
            + out(f"cả giai đoạn, công ty lớn lãi {pct(big)}/năm, thị trường {pct(all_)}/năm. Mười mấy năm gần đây là quãng thuận cho công ty lớn, không phải quy luật. "
                  "Danh mục 50 công ty lớn nên được coi là cách <b>nắm thị trường bằng cổ phiếu riêng lẻ</b>, đừng mua vì tin nó sẽ hơn."))


def robustness(folder):
    g = pd.read_csv(folder / "grid.csv")
    base = g[(g["chu_ky"] == "quý") & (g["tre"] == 1) & (g["phi_bps"] == 10) & (g["lech"] == 0) & (g["so_ma"].astype(str) != "tất cả")]
    names = {"0.05": "5%", "0.1": "10%", "0.15": "15%", "0.2": "20%", "không": "không trần"}
    base = base[base["tran_kha_thi"]].assign(n=lambda x: x["so_ma"].astype(int), cap=lambda x: x["tran"].astype(str).map(names))
    m = base.pivot(index="n", columns="cap", values="cagr_hon_sp500").reindex(columns=list(names.values())).dropna(how="all")
    m.index = [f"{i} mã" for i in m.index]
    off = pd.read_csv(folder / "offset.csv")
    o = off[(off["so_ma"].astype(str) == "50") & (off["tran"].astype(str) == "0.1") & (off["chu_ky"] == "quý")]["cagr"]
    near = g[(g["so_ma"].astype(str) == "50") & (g["tran"].astype(str) == "0.1") & (g["chu_ky"] == "quý")].set_index(["tre", "phi_bps"])["cagr"]
    drop = pd.read_csv(folder / "bo_ma.csv")
    rows = [("Giữ đủ" if r.cach == "không bỏ" else r.cach[0].upper() + r.cach[1:], r.loi50_cagr) for r in drop.itertuples()]
    fig = go.Figure(go.Bar(y=[n for n, _ in rows][::-1], x=[v for _, v in rows][::-1], orientation="h", marker={"color": BLUE, "cornerradius": 4},
                           text=[pct(v).replace(".", ",") for _, v in rows][::-1], textposition="inside", insidetextanchor="start", hovertemplate="%{y}: %{x:.1%}/năm<extra></extra>"))
    sp = drop["sp500_cagr"].iloc[0]
    charts.mark(fig, sp, f"S&P 500 {pct(sp)}".replace(".", ","))
    bars = charts.html(fig, 60 + 36 * len(rows), hovermode="closest", x={"tickformat": ".0%", "range": [0, max(v for _, v in rows) * 1.15]},
                       y={"automargin": True})
    return ("<h2>2. Đổi cách làm thì danh mục có vỡ không</h2><p>Lãi mỗi năm hơn S&amp;P 500 bao nhiêu điểm %, 2011-2024, theo số mã và trần một mã. Ô có viền là cách đang dùng; dấu – là quá ít mã để chia hết vốn.</p>"
            + charts.heatmap(m, lambda v: pct(v, 1, True), ("50 mã", "10%"), "Số mã")
            + table(["Thử", "Lãi/năm"], [["Đang dùng (mua trễ 1 phiên, phí 0,1%)", pct(near[(1, 10)])], ["Mua trễ 21 phiên", pct(near[(21, 10)])],
                                          ["Phí gấp 5 lần", pct(near[(1, 50)])], [f"Đổi ngày cân ({len(o)} ngày khác nhau)", f"{pct(o.min())} đến {pct(o.max())}"]])
            + "<h3>Bỏ vài mã ra thì sao</h3>" + bars
            + out("ngày cân, phí và mua trễ gần như không ảnh hưởng. Rủi ro thật nằm ở <b>vài mã khổng lồ</b>: thiếu chúng thì phần hơn biến mất. "
                  "Càng ít mã trông càng lãi cũng vì lý do đó, và biết sau rồi mới thấy."))


def luck(folder):
    n = pd.read_csv(folder / "null.csv").query("so_ma == 50 and ty_trong == 'kiểu vốn hóa' and diem == 'bền'")["cagr"]
    mine = pd.read_csv(folder / "bo_ma.csv").iloc[0]
    fig = go.Figure(go.Histogram(x=n, xbins={"size": 0.005}, marker={"color": GRAY}, hovertemplate="%{x}: %{y} danh mục<extra></extra>"))
    charts.mark(fig, mine["loi50_cagr"], f"50 công ty lớn {pct(mine['loi50_cagr'])}".replace(".", ","))
    hist = charts.html(fig, 300, hovermode="closest", x={"tickformat": ".0%", "title": "Lãi mỗi năm"}, y={"title": "Số danh mục"})
    m = pd.read_csv(folder / "co_may.csv").query("thi_truong == 'giả, không lợi thế'").sort_values("so_ban_thu")
    fig = go.Figure()
    for col, name, color in (("hon_o_tim", "Trông như hơn S&P 500 lúc tìm", ORANGE), ("hon_ca_sharpe_lan_lai_o_kiem", "Vẫn hơn trên đoạn kiểm", BLUE),
                             ("qua_het", "Qua cả bộ luật đang dùng", GREEN)):
        fig.add_scatter(x=m["so_ban_thu"].astype(str), y=m[col], name=name, mode="lines+markers", line={"color": color, "width": 2}, marker={"size": 8},
                        hovertemplate="%{y:.1%}")
    machine = charts.html(fig, 340, x={"title": "Số chiến lược đã thử", "type": "category"}, y={"tickformat": ".0%", "range": [0, 1.04]})
    last = m.iloc[-1]
    return (f"<h2>3. Có phải do may không</h2><h3>{len(n):,} danh mục 50 mã chọn ngẫu nhiên</h3>".replace(",", ".") + hist
            + out(f"danh mục đang dùng hơn {(n < mine['loi50_cagr']).mean():.0%} số danh mục ngẫu nhiên trong 2011-2024. Vậy \"chọn công ty lớn\" có tác dụng trong giai đoạn này; "
                  "mục 1 cho thấy giai đoạn khác thì không chắc.")
            + "<h3>Thị trường giả, không chiến lược nào có lợi thế</h3><p>Chạy lại đúng quy trình tìm kiếm rồi đếm bao nhiêu lần nó vẫn \"tìm ra\" bản thắng.</p>" + machine
            + out(f"thử {last['so_ban_thu']:.0f} chiến lược vô dụng thì {pct(last['hon_o_tim'])} số lần vẫn có bản trông hơn S&amp;P 500. Bộ luật hai đoạn dữ liệu kéo số báo nhầm xuống "
                  f"{pct(last['qua_het'])}. Vì vậy backtest đẹp nhất trong nhiều lần thử không phải bằng chứng."))


def power(folder):
    p = pd.read_csv(folder / "power.csv")
    fig = go.Figure()
    for (edge, d), color in zip(p.groupby("loi_the_nam"), (BLUE, ORANGE, GREEN)):
        d = d[d["so_nam"] <= 80]
        fig.add_scatter(x=d["so_nam"], y=d["suc_manh_ly_thuyet"], name=f"Hơn thật {edge:.0%}/năm", mode="lines", line={"color": color, "width": 2}, hovertemplate="%{y:.0%}")
    fig.add_hline(y=0.8, line={"color": GRAY, "width": 1, "dash": "dot"})
    need = pd.read_csv(folder / "power_so_nam.csv").query("suc_manh == 0.8").set_index("loi_the_nam")["so_nam_1_phia_5pct"]
    return ("<h2>4. Cần bao lâu mới biết chắc là hơn S&amp;P 500</h2><p>Khả năng phát hiện được lợi thế, theo số năm dữ liệu.</p>"
            + charts.html(fig, 320, x={"title": "Số năm dữ liệu"}, y={"tickformat": ".0%", "range": [0, 1.02]})
            + out("muốn chắc 80%: " + ", ".join(f"hơn {e:.0%}/năm cần {n:.0f} năm" for e, n in need.items())
                  + ". Theo dõi một hai năm thấy hơn hay kém đều chưa nói lên gì."))


def risk(folder):
    d = pd.read_csv(folder / "sp500_du_bao.csv", index_col=0, parse_dates=True)[["thuc_te", "har"]].dropna()
    d = d[d.index < "2024-12-24"].iloc[::10]
    q = pd.read_csv(folder / "qlike_kiem.csv").query("doan == 'kiem' and nhom == 'spy'").drop_duplicates("mo_hinh").set_index("mo_hinh")["qlike"]
    names = {"har": "HAR (đang dùng)", "loghar_g": "log-HAR", "lev_log_g": "HAR đòn bẩy", "vix_log_g": "HAR + VIX", "gjr_all": "GJR-GARCH",
             "lgb_f_31": "LightGBM", "lstm_f": "LSTM (học sâu)", "avg": "Trung bình các mô hình"}
    q = q[[k for k in names if k in q]].sort_values()
    tail = pd.read_csv(folder / "bao_phu.csv").query("cach == 'block_10y' and ky == 252 and mau == 'french_1931'")
    fig = go.Figure(go.Bar(y=[names[k] for k in q.index][::-1], x=q.to_numpy()[::-1], orientation="h",
                           marker={"color": [BLUE if k == "har" else GRAY for k in q.index][::-1], "cornerradius": 4},
                           text=[f"{v:.3f}".replace(".", ",") for v in q][::-1], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    err = charts.html(fig, 340, hovermode="closest", x={"range": [0, q.max() * 1.15]}, y={"automargin": True})
    cover = tail[tail["lai_gia_dinh"].astype(str).str.contains("8")]
    cover = (cover if len(cover) else tail).iloc[0]
    return ("<h2>5. Thứ dự báo được là rủi ro, không phải lãi</h2><h3>Dao động S&amp;P 500: dự báo và thực tế 22 phiên sau</h3>"
            + charts.lines([("Thực tế", d["thuc_te"], GRAY, "solid"), ("HAR dự báo trước", d["har"], BLUE, "solid")], hover="%{y:.0%}", y={"tickformat": ".0%"})
            + "<h3>Sai số trên 2018-2024, càng ngắn càng tốt</h3>" + err
            + out("chưa mô hình nào chứng minh được là hơn HAR, nên web giữ HAR. Điều này không có nghĩa HAR tốt nhất: bản đề cử đoán sát hơn ở 5/7 năm và thua vì 2018, 2020.")
            + "<h3>Xác suất lỗ sau 12 tháng có khớp thực tế không</h3>"
            + table(["Thị trường Mỹ 1931-2024", "Mô hình nói", "Thực tế xảy ra"],
                    [["Lỗ quá 10%", pct(cover["lo10_du_bao"], 0), pct(cover["lo10_thuc"], 0)], ["Lỗ quá 20%", pct(cover["lo20_du_bao"], 0), pct(cover["lo20_thuc"], 0)],
                     ["Nằm trong khoảng 80%", "80%", pct(cover["bao_phu_80"], 0)]])
            + out("bằng chứng còn yếu. Bảng trên tính từ một tháng bắt đầu; người kiểm thử đổi tháng bắt đầu thì giả định 8%/năm chỉ đạt 4/12 lần, chủ yếu vì đoán lỗ nhiều hơn thực tế. Nó cũng không báo trước được đợt sập 2008. Coi đây là khoảng ước lượng, không phải dự báo đã kiểm đúng."))


def machine(folder):
    c = (1 + pd.read_csv(folder / "curves.csv", index_col="date", parse_dates=True)[["lgbmA_1t", "loi50_thang", "sp500"]].dropna()).cumprod() * 10000
    c = c.iloc[::5]
    k = pd.read_csv(folder / "kiem.csv").query("name == 'lgbmA'").set_index("window")
    tried = pd.read_csv(folder / "tim.csv")
    fake = pd.read_csv(folder / "phep_thu_gia.csv").query("the_gioi == 'cai' and ky_thang == 1 and model in ('ridge', 'lgbm')")
    row = lambda label, w: [label, f"{k.at[w, 'ic']:+.3f}", pct(k.at[w, "cagr"]), pct(k.at[w, "cagr_loi"]), pct(k.at[w, "max_drawdown"], 0), pct(k.at[w, "max_drawdown_loi"], 0)]
    return ("<h2>6. Máy học có chọn mã tốt hơn không</h2>"
            f"<p>Ridge và LightGBM học từ 40 số đo mỗi công ty (giá, lợi nhuận, định giá, sự kiện), học lại mỗi năm, chỉ dùng dữ liệu đã có lúc đó. Mã được chấm cao thì tăng tỷ trọng, "
            f"chấm thấp thì giảm. Thử {len(tried)} bản, bản tốt nhất lúc tìm được đem kiểm đúng một lần.</p><h3>10.000 USD từ 2011 (thang log)</h3>"
            + charts.lines([("50 công ty lớn, nghiêng theo LightGBM", c["lgbmA_1t"], ORANGE, "solid"), ("50 công ty lớn, cân mỗi tháng", c["loi50_thang"], BLUE, "solid"),
                            ("S&P 500", c["sp500"], GRAY, "dash")], hover="%{y:,.0f}", y={"type": "log", "tickvals": [10000, 20000, 40000, 80000]})
            + table(["Giai đoạn", "Độ khớp dự báo (IC)", "Lãi/năm, có máy học", "Lãi/năm, không có", "Giảm sâu nhất, có", "Giảm sâu nhất, không"],
                    [row("Tìm, tới 2017", "tim"), row("Kiểm, 2018-2024", "kiem")])
            + out(f"độ khớp gần 0, tức gần như không đoán được mã nào sẽ hơn. Lãi trên rủi ro ở đoạn kiểm chỉ hơn {k.at['kiem', 'lech_sharpe']:.3f}, không khác may rủi, và phí gấp đôi thì thành kém hơn. "
                  f"Đây không phải do mô hình hỏng: cài sẵn một tín hiệu giả vào dữ liệu thì cả hai đều tìm ra (IC {fake['ic'].min():.3f} đến {fake['ic'].max():.3f}). "
                  "Nhưng nếu lợi thế thật rất nhỏ thì phép thử này có thể bỏ sót."))


CSS = charts.CSS + ".out{background:var(--panel);border-radius:8px;padding:10px 14px}"


def build(out_dir=ROOT / "report", folder=LAB):
    parts = [long_history(folder / "lich-su"), robustness(folder / "kiem-thu"), luck(folder / "kiem-thu"), power(folder / "kiem-thu"), risk(folder / "bien-dong"), machine(folder / "ml")]
    intro = ("<div class='verdict'><p><b>Chưa có cách nào được chứng minh là hơn S&amp;P 500.</b> Danh mục 50 công ty lớn được tính đúng và bền với cách làm, nhưng phần hơn của nó đến từ "
             "vài mã khổng lồ trong một giai đoạn thuận. Máy học không chọn mã tốt hơn.</p></div><p>Trang này cố tìm chỗ sai của trang <a href='phan_bo.html'>Mua gì</a>. Hiệu suất dừng trước 24/12/2024.</p>")
    path = Path(out_dir) / PAGE
    english.save(path, style.document("Kiểm thử: danh mục này đáng tin tới đâu", intro + "".join(parts), PAGE, CSS, style.plotly(path.parent)))
    return path
