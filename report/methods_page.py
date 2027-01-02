"""report/phuong_phap.html: kết quả N1-N7. Kết luận đạt/không tính từ CSV theo đúng luật đã đăng ký, không viết tay."""
import pandas as pd

from data.config import ROOT
from portfolio.allocate import METHODS

from . import english, style

PAGE = "phuong_phap.html"
VOL = {"roll252": "Trung bình 252 phiên (mốc)", "ewma": "EWMA 0,94", "garch": "GARCH(1,1)", "egarch": "EGARCH(1,1)", "har": "HAR"}
COV = {"sample": "Mẫu thô (mốc)", "lw": "Ledoit-Wolf", "mp": "Khử nhiễu Marchenko-Pastur", "pca": "5 nhân tố PCA"}
SIGNALS = {"res_mom": "Đà tăng sau khi trừ nhân tố Fama-French", "ou_reversal": "Hồi quy về trung bình (OU trên phần dư PCA)",
           "kalman": "Độ dốc xu hướng (Kalman)", "low_idio": "Biến động riêng thấp", "sue_eps": "Bất ngờ lợi nhuận",
           "rev_growth": "Tăng trưởng doanh thu", "margin_up": "Biên lợi nhuận rộng ra", "elastic": "Gộp cả 7 (ElasticNet)"}
PAIRS = {"static": "Tỷ lệ cặp cố định", "kalman": "Tỷ lệ cặp trôi theo Kalman"}
STATES = {"hold": "Mua rồi giữ (mốc)", "markov": "Markov hai trạng thái", "ma200": "Trung bình 200 ngày"}


def judge(tables):
    """{mã phép thử: {phương pháp: đạt?}} theo bảng "Đạt khi" trong PHUONG_PHAP_MOI.md."""
    out = {}
    t = tables["N1"].pivot_table(index="model", columns=["window", "scope"], values="qlike")
    out["N1"] = {m: bool((t.loc[m] < t.loc["roll252"]).all()) for m in VOL if m != "roll252"}
    t = tables["N2"].pivot(index="model", columns="window", values="vol")
    out["N2"] = {m: bool((t.loc[m] < t.loc["sample"]).all()) for m in COV if m != "sample"}

    def better(name, base, models):
        s = tables[name].pivot(index="model", columns="window", values=["sharpe", "max_drawdown"])
        return {m: bool((s.loc[m, "sharpe"] > s.loc[base, "sharpe"]).all()
                        and (s.loc[m, "max_drawdown"] <= s.loc[base, "max_drawdown"]).all()) for m in models}

    out["N3"] = better("N3", "equal", [m for m in METHODS if m != "equal"])
    g = tables["N4"].groupby("model")
    out["N4"] = {m: bool((g.get_group(m)["ic"] > 0).all() and (g.get_group(m)["t"] >= 2).all()) for m in SIGNALS}
    p = tables["N5"].set_index(["model", "window"])
    out["N5"] = {m: bool(p.at[(m, "tìm"), "sharpe"] > 0 and p.at[(m, "kiểm"), "low"] > 0) for m in PAIRS}
    out["N6"] = better("N6", "hold", ["markov", "ma200"])
    return out


def _table(head, rows):
    return ("<div class='wide'><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")


def _mark(ok):
    return "–" if ok is None else "<b class='yes'>✓ đạt</b>" if ok else "<span class='no'>✕ không</span>"


def _num(v, digits=2):
    return "vô nghĩa" if pd.notna(v) and abs(v) > 1000 else "–" if pd.isna(v) else f"{v:.{digits}f}"


def _pct(v, digits=1):
    return f"{v:.{digits}%}"


NOT_TRIED = [
    ("Đặt giá mua bán kiểu market maker (Avellaneda-Stoikov), mất cân bằng sổ lệnh, Hawkes", "cần dữ liệu từng mili giây và máy đặt cạnh sàn. Ở đây giữ cổ phiếu theo quý."),
    ("Quyền chọn: Dupire, Heston, SABR, SVI", "không có lịch sử giá quyền chọn miễn phí, và hệ thống không giao dịch quyền chọn."),
    ("Học sâu chọn cổ phiếu (LSTM, Transformer), học tăng cường", "đã bắt đầu rồi dừng trước khi chấm, nên không có kết luận. Máy học đơn giản hơn, trên cùng dữ liệu, không tìm thấy tín hiệu dùng được (xem trang Kiểm thử)."),
    ("XGBoost, CatBoost", "cùng họ với LightGBM đã thử ở vòng đầu, không dự báo được."),
    ("Black-Litterman", "cần một dự báo lãi đáng tin làm đầu vào. Không có thì nó trả về đúng tỷ trọng vốn hóa, tức cách đang dùng."),
    ("Đọc tin tức bằng AI, chuỗi cung ứng, dòng tiền on-chain", "không có nguồn miễn phí ghi đúng thời điểm từng tin. Dùng bản đã sửa về sau là nhìn trộm tương lai."),
]


def build(out_dir=ROOT / "report", folder=ROOT / "report"):
    tables = {n: pd.read_csv(folder / f"methods_{n}.csv") for n in ("N1", "N2", "N3", "N4", "N5", "N6", "N7")}
    ok = judge(tables)
    n1 = tables["N1"].pivot_table(index="model", columns=["scope", "window"], values="qlike")
    n2 = tables["N2"].pivot(index="model", columns="window", values="vol")
    get = {n: tables[n].set_index(["model", "window"]) for n in ("N3", "N4", "N5", "N6", "N7")}
    passed = sum(sum(v.values()) for v in ok.values())
    tried = sum(len(v) for v in ok.values())
    cell = lambda n, m, w, c: get[n].at[(m, w), c] if (m, w) in get[n].index else float("nan")
    s7 = lambda m, w: cell("N7", m, w, "sharpe")
    keeps = all(s7("d", w) >= s7("c", w) - 0.05 for w in ("tìm", "kiểm"))
    body = (
        f"<div class='verdict'><p><b>{passed} trong {tried} phương pháp đạt luật đã chốt trước, cả {passed} đều là dự báo độ dao động, không cái nào dự báo được lãi.</b> "
        "Trang <a href='phan_bo.html'>Mua gì</a> dùng HAR để ước lượng rủi ro và lấy 50 công ty lớn nhất để chia vốn.</p></div>"
        "<p>Luật và tham số được ghi lại trước khi chạy. Mỗi phương pháp phải đạt ở <b>cả hai</b> giai đoạn: tìm (tới 2017) và kiểm (2018-2024). Đạt một nửa thì "
        "coi như may. Giai đoạn kiểm đã được các vòng trước nhìn qua, nên bằng chứng yếu hơn dữ liệu hoàn toàn mới.</p>"
        "<h2>1. Dự báo độ dao động</h2><p>Sai số QLIKE, càng thấp càng tốt. 60 cổ phiếu giao dịch nhiều nhất mỗi năm và chỉ số S&amp;P 500.</p>"
        + _table(["Cách", "Cổ phiếu, tìm", "Cổ phiếu, kiểm", "Chỉ số, tìm", "Chỉ số, kiểm", "Kết quả"],
                 [[VOL[m], *[_num(n1.at[m, (s, w)], 3) for s in ("cổ phiếu", "chỉ số") for w in ("tìm", "kiểm")], _mark(ok["N1"].get(m))] for m in VOL])
        + "<p><b>Dùng:</b> HAR, vì đạt ở cả bốn ô và sai ít nhất ở giai đoạn kiểm. EGARCH cho ra số khổng lồ ở vài mã nên không dùng được.</p>"
        "<h2>2. Đo mức cùng lên cùng xuống</h2><p>Dựng danh mục ít dao động nhất từ 100 mã, rồi đo dao động thật ở quý sau. Càng thấp càng tốt.</p>"
        + _table(["Cách", "Tìm", "Kiểm", "Kết quả"], [[COV[m], _pct(n2.at[m, "tìm"], 2), _pct(n2.at[m, "kiểm"], 2), _mark(ok["N2"].get(m))] for m in COV])
        + "<p><b>Dùng:</b> giữ Ledoit-Wolf đang có. Các cách gần như bằng nhau, không có lý do để đổi.</p>"
        "<h2>3. Chia vốn trên các mã tăng trưởng</h2><p>Phải lãi trên rủi ro (Sharpe) cao hơn chia đều và không sụt sâu hơn.</p>"
        + _table(["Cách", "Sharpe, tìm", "Sharpe, kiểm", "Giảm sâu, tìm", "Giảm sâu, kiểm", "Kết quả"],
                 [[METHODS[m] + (" (mốc)" if m == "equal" else ""), _num(cell("N3", m, "tìm", "sharpe")), _num(cell("N3", m, "kiểm", "sharpe")),
                   _pct(cell("N3", m, "tìm", "max_drawdown")), _pct(cell("N3", m, "kiểm", "max_drawdown")), _mark(ok["N3"].get(m))] for m in METHODS])
        + "<p><b>Rút ra:</b> đổi cách chia không cứu được danh sách mã. S&amp;P 500 cùng lúc đạt Sharpe "
        f"{_num(cell('N3', 'sp500', 'tìm', 'sharpe'))} và {_num(cell('N3', 'sp500', 'kiểm', 'sharpe'))}.</p>"
        "<h2>4. Tín hiệu chọn mã</h2><p>Rank IC: thứ hạng tín hiệu khớp thứ hạng lãi 3 tháng sau tới đâu (0 là không biết gì). t từ 2 trở lên mới đáng tin.</p>"
        + _table(["Tín hiệu", "IC, tìm", "t", "IC, kiểm", "t", "Kết quả"],
                 [[SIGNALS[m], *[_num(cell("N4", m, w, c), 3 if c == "ic" else 1) for w in ("tìm", "kiểm") for c in ("ic", "t")], _mark(ok["N4"][m])] for m in SIGNALS])
        + "<p><b>Rút ra:</b> không tín hiệu nào chọn được mã. Mô hình gộp tự bỏ hết cả 7 tín hiệu, tức nó cũng thấy không có gì để học. "
        "Công ty có biên lợi nhuận rộng ra còn lãi <b>kém</b> hơn ở giai đoạn đầu: tin tốt thường đã nằm trong giá.</p>"
        "<h2>5. Giao dịch cặp cùng ngành</h2><p>Mua mã rẻ, bán khống mã đắt trong cặp đi cùng nhau (Engle-Granger, Johansen, chu kỳ OU 5-40 phiên).</p>"
        + _table(["Cách", "Sharpe, tìm", "Sharpe, kiểm", "Khoảng 95% lúc kiểm", "Kết quả"],
                 [[PAIRS[m], _num(cell("N5", m, "tìm", "sharpe")), _num(cell("N5", m, "kiểm", "sharpe")),
                   f"{_num(cell('N5', m, 'kiểm', 'low'))} đến {_num(cell('N5', m, 'kiểm', 'high'))}", _mark(ok["N5"][m])] for m in PAIRS])
        + "<p><b>Rút ra:</b> lỗ ở giai đoạn tìm sau phí 0,1% mỗi chân, giai đoạn kiểm không khác 0. Bỏ.</p>"
        "<h2>6. Đoán trạng thái thị trường để ra vào</h2>"
        + _table(["Cách", "Sharpe 1946-1999", "Sharpe 2000-2024", "Giảm sâu 1946-1999", "Giảm sâu 2000-2024", "Kết quả"],
                 [[STATES[m], *[_num(cell("N6", m, w, "sharpe")) for w in ("1946-1999", "2000-2024")],
                   *[_pct(cell("N6", m, w, "max_drawdown"), 0) for w in ("1946-1999", "2000-2024")], _mark(ok["N6"].get(m))] for m in STATES])
        + "<p><b>Rút ra:</b> giảm được mức sụt, nhưng lãi mỗi năm thấp hơn ở cả hai giai đoạn và Sharpe chỉ hơn từ 2000. Không dùng để ra vào.</p>"
        "<h2>7. Dựng danh mục toàn cổ phiếu</h2>"
        + _table(["Cách", "Lãi/năm, tìm", "Lãi/năm, kiểm", "Sharpe, tìm", "Sharpe, kiểm"],
                 [[n, _pct(cell("N7", m, "tìm", "cagr")), _pct(cell("N7", m, "kiểm", "cagr")), _num(s7(m, "tìm")), _num(s7(m, "kiểm"))]
                  for m, n in (("c", "50 công ty lớn nhất"), ("d", "70% công ty lớn, 30% mã tăng trưởng"), ("b", "Mã tăng trưởng, chỗ trống lấp bằng công ty lớn"),
                               ("a", "Chỉ mã tăng trưởng"), ("sp500", "S&amp;P 500"))])
        + "<p><b>Dùng:</b> " + ("bản trộn 70/30, vì không kém bản 50 công ty lớn quá mức cho phép." if keeps else
                               "50 công ty lớn nhất. Bản trộn kém hơn quá mức cho phép đã chốt trước (0,05 Sharpe) ở ít nhất một giai đoạn.")
        + "</p><p class='warn'><b>Đính chính.</b> Trước đây trang lọc cổ phiếu ghi bộ lọc tăng trưởng \"ngang S&amp;P 500\" (13,5% so 14,1%). Số đó chỉ tính những quý bộ lọc có mã. "
        f"Tính cả lúc không có mã nào để mua, cách đó lãi {_pct(cell('N7', 'a', 'cả hai', 'cagr'))}/năm so với {_pct(cell('N7', 'sp500', 'cả hai', 'cagr'))}.</p>"
        "<h2>Không thử, và vì sao</h2><dl>" + "".join(f"<dt>{a}</dt><dd>{b[0].upper() + b[1:]}</dd>" for a, b in NOT_TRIED) + "</dl>"
        f"<p class='note'>Tính cả các phép thử này, sổ experiments.csv ghi {style.total_trials()} bản đã thử ở mọi vòng.</p>")
    path = out_dir / PAGE
    english.save(path, style.document("Phương pháp mới: cái nào dùng được", body, PAGE, ".yes{color:var(--good)}.no{color:var(--muted)}"))
    return path
