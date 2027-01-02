"""Dựng giáo trình: markdown + hình SVG -> HTML -> PDF (Edge không cửa sổ) có mục lục số trang và dấu trang.

Chạy: .venv/Scripts/python docs/giao_trinh/dung.py   (vẽ lại hình: hinh.py; chạy lại bài code: --lab)
Cần thêm trong .venv: matplotlib, markdown, latex2mathml, pymupdf (không nằm trong requirements vì hệ thống không dùng).
"""
import base64
import html
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import latex2mathml.converter
import markdown
import pymupdf
from websockets.sync.client import connect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs/giao_trinh_quant.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BOX = {"muc-tieu": "Mục tiêu", "vi-du": "Ví dụ", "dinh-nghia": "Định nghĩa", "chu-y": "Chú ý", "du-an": "Trong dự án", "nang-cao": "Nâng cao",
       "tom-tat": "Tóm tắt chương", "bai-tap": "Bài tập"}
TITLE = "Giáo trình đầu tư định lượng"


def tex(code, display=False):
    code = re.sub(r"(\d+),(\d+)(?=\s*\^)", r"{\1,\2}", code)  # số thập phân có mũ
    code = re.sub(r"\\bar (\w)", r"\\overline{\1}", re.sub(r"(?<=\d),(?=\d)", "{,}", code))
    out = latex2mathml.converter.convert(code, display="block" if display else "inline")
    for _ in range(3):  # 0,05 là một số, không phải hai số cách nhau dấu phẩy
        out = re.sub(r"<mn>([\d.,]+)</mn>(?:<mrow>)?<mo[^>]*>(?:,|&#x0002C;)</mo>(?:</mrow>)?<mn>(\d+)</mn>", r"<mn>\1,\2</mn>", out)
    out = re.sub(r"<mn>(\d+)</mn><mo[^>]*>(?:,|&#x0002C;)</mo><(msup|msub|msubsup)><mn>(\d+)</mn>", r"<\2><mn>\1,\3</mn>", out)
    return out


class Book:
    def __init__(self):
        self.part = self.chapter = -1
        self.toc, self.keep, self.count = [], {}, {}

    def hold(self, text, block=True):
        key = f"GIUCHO{len(self.keep)}X"
        self.keep[key] = text
        return f"\n\n{key}\n\n" if block else key

    def number(self, kind):
        self.count[kind] = self.count.get(kind, 0) + 1
        return f"{self.label}.{self.count[kind]}"

    def inline(self, s):
        s = re.sub(r"`([^`]+)`", lambda m: self.hold(f"<code>{html.escape(m[1])}</code>", False), s)
        s = re.sub(r"\$([^$\n]+)\$", lambda m: self.hold(tex(m[1]), False), s)
        return markdown.markdown(s)[3:-4]

    def body(self, s):
        """Một khúc văn bản không chứa ô :::."""
        s = re.sub(r"```(\w*)\n(.*?)```", lambda m: self.hold(f"<pre>{html.escape(m[2].rstrip())}</pre>"), s, flags=re.S)
        s = re.sub(r"\{\{code: (.+?)\}\}", lambda m: self.code(m[1]), s)
        s = re.sub(r"\$\$(.+?)\$\$", lambda m: self.hold(f"<div class='eq'>{tex(m[1].strip(), True)}</div>"), s, flags=re.S)
        s = re.sub(r"`([^`\n]+)`", lambda m: self.hold(f"<code>{html.escape(m[1])}</code>", False), s)
        s = re.sub(r"\$([^$\n]+)\$", lambda m: self.hold(tex(m[1]), False), s)
        s = re.sub(r"\{\{hinh: (\w+) \| (.+?)\}\}", self.figure, s, flags=re.S)
        s = re.sub(r"\{\{bang: (.+?)\}\}\n((?:\|.*\n?)+)", self.table, s)
        return markdown.markdown(s, extensions=["tables", "sane_lists"])

    def code(self, name):
        src = (HERE / "lab" / f"{name}.py").read_text(encoding="utf-8").rstrip()
        out = (HERE / "lab" / f"{name}.txt").read_text(encoding="utf-8").rstrip()
        return self.hold(f"<pre>{html.escape(src)}</pre><p class='nhan'>Kết quả khi chạy</p><pre class='ra'>{html.escape(out)}</pre>")

    def figure(self, m):
        path = HERE / "hinh" / f"{m[1]}.svg"
        assert path.exists(), path
        svg = path.read_text(encoding="utf-8")
        svg = svg[svg.index("<svg"):]
        ids = set(re.findall(r'\bid="([^"]+)"', svg))
        svg = re.sub(r'(id="|url\(#|href="#)([^")]+)', lambda k: k[1] + (m[1] + "-" + k[2] if k[2] in ids else k[2]), svg)
        svg = re.sub(r'(<svg[^>]*?) width="([\d.]+)pt" height="[\d.]+pt"', r'\1 style="width:\2pt;max-width:100%;height:auto"', svg, count=1)
        self.used.add(m[1])
        return self.hold(f"<figure>{svg}<figcaption><b>Hình {self.number('h')}.</b> {self.inline(m[2])}</figcaption></figure>")

    def table(self, m):
        body = markdown.markdown(m[2], extensions=["tables"])
        cols = m[2].splitlines()[0].count("|") - 1
        return self.hold(f"<div class='bang{' hep' if cols > 6 else ''}{' dai' if m[2].count(chr(10)) > 22 else ''}'><p class='tieu-de'><b>Bảng {self.number('b')}.</b> {self.inline(m[1])}</p>{body}</div>")

    def text(self, s):
        parts = re.split(r"^::: *([\w-]+) *(.*?)\n(.*?)^:::[ ]*$", s, flags=re.S | re.M)
        out = []
        for i in range(0, len(parts), 4):
            out.append(self.body(parts[i]))
            if i + 3 < len(parts):
                kind, title, inner = parts[i + 1:i + 4]
                head = BOX[kind]
                if kind == "vi-du":
                    head += " " + self.number("v")
                if title:
                    head = f"{head}. {self.inline(title)}" if kind != "muc-tieu" else f"{head}. {title}"
                out.append(f"<div class='o {kind}'><p class='dau'>{head}</p>{self.body(inner)}</div>")
        return "".join(out)

    def build(self, source):
        self.used = set()
        out = []
        for chunk in re.split(r"^(?=#{1,3} )", source, flags=re.M):
            m = re.match(r"(#{1,3}) (.+)\n", chunk)
            if not m:
                assert not chunk.strip(), chunk[:80]
                continue
            level, title, rest = len(m[1]), m[2].strip(), chunk[m.end():]
            key = f"m{len(self.toc)}"
            if level == 1:
                name, _, sub = title.partition(". ")
                self.toc.append((1, title, key))
                out.append(f"<section class='phan'><h1 id='{key}'><span>{name if sub else ""}</span>{sub or name}</h1>{self.text(rest)}@@PHAN{key}@@</section>")
                self.appendix = name.startswith("Phụ")
            elif level == 2:
                self.count, self.section = {}, 0
                if title.startswith("Phụ lục"):
                    self.label = title.split()[2].rstrip(".")
                    name, _, sub = title.partition(". ")
                else:
                    self.chapter += 1
                    self.label, name, sub = str(self.chapter), f"Chương {self.chapter}", title
                self.toc.append((2, f"{name}. {sub}", key))
                out.append(f"<h2 id='{key}'><span>{name}</span>{sub}</h2>{self.text(rest)}")
            else:
                self.section += 1
                full = f"{self.label}.{self.section} {title}"
                self.toc.append((3, full, key))
                out.append(f"<h3 id='{key}'>{self.inline(full)}</h3>{self.text(rest)}")
        text = "".join(out)
        for _ in range(4):
            text = re.sub(r"<p>(GIUCHO\d+X)</p>", lambda m: self.keep[m[1]] if self.keep[m[1]].startswith(("<div", "<fig", "<pre")) else m[0], text)
            text = re.sub(r"GIUCHO\d+X", lambda m: self.keep[m[0]], text)
        group = None
        lists = {}
        for lv, title, key in self.toc:
            if lv == 1:
                group = lists.setdefault(key, [])
            elif lv == 2:
                group.append(f"<li>{title}</li>")
        text = re.sub(r"@@PHAN(m\d+)@@", lambda m: "<ul>" + "".join(lists[m[1]]) + "</ul>", text)
        assert "GIUCHO" not in text and "{{" not in text and ":::" not in text, re.findall(r".{60}(?:GIUCHO|\{\{|:::).{60}", text)[:3]
        return text

    def contents(self, pages):
        rows = [f"<a class='c{lv}' href='#{k}'><span>{self.inline(t) if lv > 1 else t}</span><i></i><b>{pages.get(k, 0) or ''}</b></a>" for lv, t, k in self.toc if lv < 3]
        text = "<nav><h2 class='ml'>Mục lục</h2>" + "".join(rows) + "</nav>"
        return re.sub(r"GIUCHO\d+X", lambda m: self.keep[m[0]], text)


class Browser:
    def __enter__(self):
        self.proc = subprocess.Popen([EDGE, "--headless=new", "--disable-gpu", "--remote-debugging-port=9377", "--remote-allow-origins=*",
                                      f"--user-data-dir={ROOT / '.cache/edge_sach'}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9377/json"))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except (OSError, StopIteration):
                time.sleep(0.5)
        self.ws, self.n = connect(page["webSocketDebuggerUrl"], max_size=None).__enter__(), 0
        self("Page.enable")
        return self

    def __call__(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            got = json.loads(self.ws.recv(timeout=180))
            if got.get("id") == self.n:
                assert "error" not in got, got
                return got["result"]

    def pdf(self, path):
        self("Page.navigate", url=path.as_uri())
        while self("Runtime.evaluate", expression="document.readyState + document.fonts.status")["result"]["value"] != "completeloaded":
            time.sleep(0.3)
        font = "font-family:Cambria;font-size:11px;color:#5b6670;width:100%;padding:0 18mm"
        raw = self("Page.printToPDF", printBackground=True, preferCSSPageSize=True, displayHeaderFooter=True, generateDocumentOutline=True, generateTaggedPDF=True,
                   headerTemplate=f"<div style='{font};text-align:right'>{TITLE}</div>",
                   footerTemplate=f"<div style='{font};text-align:center'><span class='pageNumber'></span></div>")["data"]
        return base64.b64decode(raw)

    def __exit__(self, *_):
        try:
            self("Browser.close")
        finally:
            self.proc.wait(20)


def heading_pages(doc, toc):
    """Trang của từng đề mục, lấy từ dấu trang của PDF theo đúng thứ tự."""
    marks = [(re.sub(r"\s+", "", t), p) for _, t, p in doc.get_toc()]
    pages, at = {}, 0
    for lv, title, key in toc:
        if lv == 3:
            continue
        want = re.sub(r"\s+", "", title.split(". ", 1)[-1])
        at = next(i for i in range(at, len(marks)) if marks[i][0].endswith(want))
        pages[key] = marks[at][1]
        at += 1
    return pages


def labs():
    procs = [(p, subprocess.Popen([sys.executable, "-X", "utf8", str(p)], cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8")) for p in sorted((HERE / "lab").glob("lab*.py"))]
    for p, proc in procs:
        out = proc.communicate()[0]
        assert proc.returncode == 0, p
        p.with_suffix(".txt").write_text(out, encoding="utf-8")


def main():
    if "--lab" in sys.argv:
        labs()
    book = Book()
    body = book.build("\n\n".join((HERE / f"{i}.md").read_text(encoding="utf-8") for i in range(8) if (HERE / f"{i}.md").exists()))
    unused = {p.stem for p in (HERE / "hinh").glob("*.svg")} - book.used
    print("hình chưa dùng:", unused or "không")
    shell = (HERE / "vo.html").read_text(encoding="utf-8")
    page = ROOT / ".cache/giao_trinh.html"
    pages = {}
    with Browser() as edge:
        for _ in range(3):
            page.write_text(shell.replace("@@MUCLUC@@", book.contents(pages)).replace("@@THAN@@", body), encoding="utf-8")
            raw = edge.pdf(page)
            doc = pymupdf.open(stream=raw)
            new = heading_pages(doc, book.toc)
            if new == pages:
                break
            pages = new
        else:
            raise RuntimeError("mục lục chưa ổn định")
    doc.set_metadata({"title": TITLE, "subject": "Từ số không tới mức xin việc, qua dự án quant_finance", "creationDate": "", "modDate": ""})
    doc.save(OUT, garbage=3, deflate=True)
    print(OUT, len(doc), "trang", round(OUT.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
