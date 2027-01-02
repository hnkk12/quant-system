"""Khung chung của các trang report: thanh điều hướng, CSS, dạng số và tên hiển thị tiếng Việt."""
import re
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from data.config import ROOT

# (file, tên trên thanh điều hướng, xem để làm gì); thứ tự này dùng ở mọi trang
MAIN = [
    ("phan_bo.html", "Mua gì", "Đi từ thị trường, lọc mã, phân tích, chia vốn, thử rủi ro tới danh mục cuối."),
    ("watchlist.html", "Giá và theo dõi", "Đối chiếu giá trực tiếp với danh mục; trạng thái BTC, ETH."),
    ("hang_ngay.html", "Hằng ngày", "Rủi ro đến từ đâu, ba sổ giả lập đang lãi lỗ bao nhiêu, sổ thành tích có bị sửa không."),
]
EVIDENCE = [
    ("index.html", "Tóm tắt", "Câu trả lời ngắn: hệ thống có hơn mua rồi giữ không."),
    ("kiem_thu.html", "Kiểm thử", "Cố phá danh mục đang dùng: gần 100 năm lịch sử, thị trường giả, đổi mọi tham số."),
    ("trung_hoa.html", "Gộp tín hiệu", "276 tín hiệu yếu gộp lại, bộ tối ưu và bản mua/bán khống: có tài chọn mã không."),
    ("phuong_phap.html", "Phương pháp mới", "Cái nào được đưa vào trang Mua gì, cái nào bị loại và vì sao."),
    ("holdout.html", "Kiểm cuối", "Kết quả 24 tháng để riêng, chỉ mở một lần sau khi đã chốt cách làm."),
    ("models.html", "So phương án", "Mọi cách đã thử trên quá khứ ở vòng đầu, kể cả những cách thua."),
    ("thu_nghiem.html", "Đã thử gì", "Bảy họ chiến lược thử sau đó và vì sao dừng lại."),
    ("research.html", "Tín hiệu", "Từng chỉ số có dự báo được gì không."),
    ("backtest.html", "Công thức gốc", "Công thức ban đầu chạy trên quá khứ ra sao, tính cả phí và vốn lớn."),
    ("risk.html", "Rủi ro công thức gốc", "Công thức ban đầu từng mất bao nhiêu. Rủi ro của danh mục hiện tại nằm ở trang Mua gì."),
]
PAGES = MAIN + EVIDENCE

NAMES = {
    "sp500": "Mốc: S&P 500 (tính cả cổ tức)", "btc": "Mốc: chỉ giữ BTC", "6040": "Mốc: 60% S&P 500, 40% tiền mặt",
    "formula_equal": "Công thức gốc, chia đều", "formula_inverse_vol": "Công thức gốc, chia theo biến động",
    "formula_optimize": "Công thức gốc, tối ưu tỷ trọng", "ridge_equal": "Học máy Ridge, chia đều",
    "ridge_inverse_vol": "Học máy Ridge, chia theo biến động", "ridge_optimize": "Học máy Ridge, tối ưu tỷ trọng",
    "lgbm_equal": "Học máy LightGBM, chia đều", "lgbm_inverse_vol": "Học máy LightGBM, chia theo biến động",
    "lgbm_optimize": "Học máy LightGBM, tối ưu tỷ trọng",
    "S1": "50 mã ít biến động", "S2": "Đà tăng, có lọc thị trường", "S3": "50 mã chất lượng",
    "S4": "S&P 500, lọc trung bình 200 ngày", "S5": "Công thức gốc, 50 mã", "S6": "Học máy tốt nhất, chia đều",
    "S7": "LightGBM bỏ ảnh hưởng quy mô",
    "C1": "BTC, lọc 200 ngày", "C2": "BTC + ETH, lọc 200 ngày", "C3": "10 coin lớn theo xu hướng",
    "C4": "BTC, giới hạn biến động 40%",
    "P1": "80% S&P 500, 10% BTC, 10% tiền mặt", "P2": "Ghép cổ phiếu và crypto theo rủi ro",
    "P3": "60% S&P 500, 10% BTC+ETH có lọc, 30% tiền mặt",
    "ADV_equal": "Tham chiếu: 15 mã giao dịch nhiều nhất, chia đều",
    "ADV_inverse_vol": "Tham chiếu: 15 mã giao dịch nhiều nhất, chia theo biến động",
    "crypto_formula_equal": "Công thức gốc crypto",
}


def label(key, fallback=None):
    """Tên tiếng Việt của một mã phương án; dạng 'mã: biến thể' cũng đổi phần mã."""
    head, sep, rest = str(key).partition(":")
    if head in NAMES:
        return NAMES[head] + sep + rest
    return fallback or str(key)


# màu theo vai trò; bản tối chọn riêng, không đảo màu
_LIGHT = ("color-scheme:light;--bg:#fff;--panel:#f7f8fa;--ink:#191919;--muted:#5f6368;--line:#dcdfe4;--link:#1a5fae;"
          "--accent:#257de0;--accent-soft:#eaf3fd;--good:#146c2e;--good-soft:#dff3e4;--bad:#b3261e;--bad-soft:#fde8e8;"
          "--warn:#b26a00;--warn-soft:#fdf3e0;--fade:rgba(0,0,0,.13)")
_DARK = ("color-scheme:dark;--bg:#14161a;--panel:#1d2026;--ink:#ececec;--muted:#a3a8b0;--line:#343943;--link:#7db8f5;"
         "--accent:#338ced;--accent-soft:#1b2a3d;--good:#7ed491;--good-soft:#173322;--bad:#f59a94;--bad-soft:#431f1f;"
         "--warn:#eab35a;--warn-soft:#3a2c12;--fade:rgba(255,255,255,.12)")
THEME = f""":root{{{_LIGHT}}}@media(prefers-color-scheme:dark){{:root:not([data-theme=light]){{{_DARK}}}}}
:root[data-theme=dark]{{{_DARK}}}
*{{box-sizing:border-box}}body{{font-family:system-ui,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink);
max-width:1150px;margin:0 auto;padding:0 16px 48px;line-height:1.55}}a{{color:var(--link)}}
a:focus-visible,button:focus-visible,summary:focus-visible,input:focus-visible,select:focus-visible{{outline:2px solid var(--accent);outline-offset:2px}}
header.top{{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0 8px;margin-bottom:16px}}
nav{{display:flex;flex-wrap:wrap;gap:4px 6px;align-items:center;font-size:15px}}
nav a{{padding:5px 12px;border-radius:8px;text-decoration:none;color:var(--ink);white-space:nowrap}}
nav a:hover{{background:var(--panel)}}nav a[aria-current]{{background:var(--accent-soft);color:var(--link);font-weight:600}}
nav.sub{{font-size:13px;margin-top:6px}}nav.sub a{{padding:3px 9px;color:var(--muted)}}nav.sub a[aria-current]{{color:var(--link)}}
#theme{{margin-left:auto;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:5px 12px;
font:inherit;font-size:13px;cursor:pointer}}
input,select,button{{font:inherit;font-size:14px}}input[type=search],select{{background:var(--bg);color:var(--ink);
border:1px solid var(--line);border-radius:6px;padding:4px 8px}}
.js-plotly-plot .main-svg{{background:transparent!important}}.js-plotly-plot .main-svg .bg{{fill:transparent!important}}
.js-plotly-plot text{{fill:var(--ink)!important}}.js-plotly-plot .gridlayer path,.js-plotly-plot .zerolinelayer path{{stroke:var(--line)!important}}
.js-plotly-plot .hoverlayer .bg,.js-plotly-plot .hoverlayer rect,.js-plotly-plot .hoverlayer .hovertext path{{fill:var(--panel)!important;stroke:var(--line)!important}}
@media(max-width:600px){{header.top{{position:static}}nav{{font-size:14px}}nav a{{padding:5px 8px}}}}@media print{{header.top{{display:none}}}}
"""
CSS = THEME + """h1{font-size:26px;line-height:1.25;margin:8px 0 12px}
h2{font-size:20px;margin:32px 0 8px}h3{font-size:16px;margin:20px 0 6px}p,li,dd,summary{overflow-wrap:anywhere}
table{border-collapse:collapse;font-size:13px;margin:8px 0 20px;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid var(--line);
padding:6px 10px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left;white-space:normal;
min-width:140px;position:sticky;left:0;background:var(--bg)}thead th{vertical-align:bottom;white-space:normal;color:var(--muted);font-weight:600}
.note{color:var(--muted)}.warn{border-left:4px solid var(--warn);background:var(--warn-soft);border-radius:0 8px 8px 0;padding:8px 14px;margin:12px 0}
.verdict{border-left:4px solid var(--accent);border-radius:0 8px 8px 0;padding:8px 14px;margin:12px 0;background:var(--accent-soft)}
.toc{font-size:14px;margin:8px 0}.toc a{display:inline-block;margin:0 14px 4px 0}h2,h3{scroll-margin-top:96px}
.wide{overflow-x:auto;max-width:100%}dt{font-weight:600}dd{margin:0 0 6px}ul{padding-left:20px}details{margin:8px 0}summary{cursor:pointer}"""
# đặt chủ đề trước khi vẽ trang để không nháy màu
HEAD = ("<script>try{const t=localStorage.getItem('theme');if(t)document.documentElement.dataset.theme=t}catch(e){}</script>")
TOGGLE = """<script>(()=>{const b=document.getElementById('theme'),r=document.documentElement,
dark=()=>r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme:dark)').matches,
say=()=>{b.textContent=dark()?'Nền sáng':'Nền tối'};b.onclick=()=>{r.dataset.theme=dark()?'light':'dark';
try{localStorage.setItem('theme',r.dataset.theme)}catch(e){}say()};say()})()</script>"""


def nav(current):
    def links(pages, active):
        return "".join(f"<a href='{f}'{' aria-current=page' if f == active else ''}>{name}</a>" for f, name, _ in pages)

    inside = current in [f for f, _, _ in EVIDENCE]
    evidence = f"<a href='index.html'{' aria-current=true' if inside else ''}>Bằng chứng</a>"
    sub = f"<nav class='sub' aria-label='Các trang bằng chứng'>{links(EVIDENCE, current)}</nav>" if inside else ""
    return (f"<header class='top'><nav aria-label='Các trang'>{links(MAIN, current)}{evidence}"
            f"<button type='button' id='theme'>Nền tối</button></nav>{sub}</header>{TOGGLE}")


def plotly(folder):
    """Thư viện biểu đồ dùng chung một file cạnh các trang (không nhúng 5 MB vào từng trang); trả thẻ script."""
    path = Path(folder) / "plotly.min.js"
    code = get_plotlyjs()
    if not path.exists() or path.stat().st_size != len(code.encode("utf-8")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(code.encode("utf-8"))
    return "<script src='plotly.min.js'></script>"


def total_trials(path=ROOT / "experiments.csv"):
    """Tổng số bản khác nhau đã thử ở mọi vòng, theo sổ."""
    return len(pd.read_csv(path, dtype=str).drop_duplicates(["stage", "market", "name", "config"]))


# 1,234.5 -> 1.234,5 và 15.2 -> 15,2; "10.000" (đã là kiểu Việt) và "0,019" giữ nguyên
_THOUSANDS = re.compile(r"(?<![\w.,])([1-9]\d{0,2}(?:,\d{3})+)(\.\d+)?(?![\w]|[.,]\d)")
_DECIMAL = re.compile(r"(?<![\w.,])(?![1-9]\d{0,2}\.\d{3}(?!\d))(\d+)\.(\d+)(?![\w]|[.,]\d)")
_SKIP = re.compile(r"(<script\b.*?</script>|<style\b.*?</style>|<[^>]*>)", re.S)


def vi(html):
    """Đổi dạng số trong phần chữ sang kiểu Việt; không đụng thẻ, thuộc tính, script, style."""
    parts = _SKIP.split(html)
    for i in range(0, len(parts), 2):
        text = _THOUSANDS.sub(lambda m: m[1].replace(",", ".") + (m[2] or "").replace(".", ","), parts[i])
        parts[i] = _DECIMAL.sub(r"\1,\2", text)
    return "".join(parts)


def contents(body):
    """(mục lục, body có id ở h2) cho trang dài."""
    titles = []

    def anchor(m):
        titles.append(m[1])
        return f"<h2 id='m{len(titles)}'>{m[1]}</h2>"

    body = re.sub(r"<h2>(.*?)</h2>", anchor, body)
    if len(titles) < 3:
        return "", body
    links = "".join(f"<a href='#m{i}'>{t}</a>" for i, t in enumerate(titles, 1))
    return f"<p class='toc'><b>Trên trang này:</b> {links}</p>", body


def document(title, body, current, css="", head=""):
    if current not in ("index.html", "phan_bo.html"):
        toc, body = contents(body)
        body = toc + body
    body = vi(body)
    return ("<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{title}</title>{HEAD}<style>{CSS}{css}</style>{head}"
            f"</head><body>{nav(current)}<h1>{title}</h1>{body}</body></html>")
