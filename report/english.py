"""Bản tiếng Anh của mọi trang: dịch HTML tiếng Việt đã dựng bằng bảng câu report/english.tsv, ghi vào report/en/.

Số, ngày, mã cổ phiếu và thẻ trong câu được thay bằng chỗ trống nên một dòng dịch dùng lại được khi số đổi.
Câu chưa có trong bảng thì giữ tiếng Việt và được đếm khi ghi trang. Dựng lại mọi trang đang có: python -m report.english
"""
import json
import re
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).with_name("english.tsv")
ACCENT = re.compile(r"[À-ÃÈ-ÊÌÍÒ-ÕÙÚÝà-ãè-êìíò-õùúýĂăĐđĨĩŨũƠơƯưẠ-ỹ]")
INLINE = r"</?(?:b|i|em|strong|a|span|br|code|sub|sup|small)\b[^>]*>"
_PIECE = re.compile(r"(<script\b.*?</script>|<style\b.*?</style>|<!--.*?-->|<[^>]*>)", re.S)
_INLINE = re.compile(INLINE)
_TICKER = r"(?!(?:BTC|ETH|USD|ETF|HAR|IC|VN|NYSE|VIX|SEC|AQR|FRED|CAPM|GARCH|PBO|DSR|IR|TC|CVaR|TB|THAM|ERC|HRP|SHAP|LSTM)\b)[A-Z]{2,5}(?:-[A-Z])?"
_TOKEN = re.compile(
    rf"(?P<tag>{INLINE})|(?P<keep>%\{{[^}}]*\}}|\$\{{[^}}]*\}}|&[a-z#0-9]+;)|(?P<date>\b\d{{1,2}}/\d{{1,2}}/\d{{4}}\b)"
    rf"|(?P<names>\b(?:{_TICKER}|[A-Z])(?:, (?:{_TICKER}|[A-Z]\b))+|\b{_TICKER}\b(?![/&]))"
    r"|(?P<num>(?:(?<![\w.,%)>])[+−-])?(?<![\w.,])\d+(?:[.,]\d+)*(?![\w]))")
_SENTENCE = re.compile(r"(?<=[.?!:;])\s+")
_MONTH = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_MARK = re.compile(r"\{day\}|\{(\d+)\}|#")


_VN_NUMBER = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+")
_PLAIN = re.compile(r"[-+−±~<>≤≥ ]*(?:\d{1,2}/\d{1,2}/\d{4}|(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+)\s*%?)")


def number(text):
    """1.234,5 -> 1,234.5; số không theo kiểu Việt thì giữ nguyên."""
    return text.translate(str.maketrans(".,", ",.")) if _VN_NUMBER.fullmatch(text) else text


def split(text):
    """(câu có chỗ trống #, [giá trị tiếng Anh của từng chỗ trống])."""
    values = []

    def hold(m):
        v = m[0]
        if m["date"]:
            d, mo, y = map(int, v.split("/"))
            v = f"{d} {_MONTH[mo - 1]} {y}" if 1 <= mo <= 12 else v
        elif m["num"]:
            v = v[0] + number(v[1:]) if v[0] in "+-−" else number(v)
        values.append(v)
        return "#"
    return re.sub(r"\s+", " ", _TOKEN.sub(hold, text.replace("#", "").replace("&amp;", "&"))), values


@lru_cache(1)
def table():
    rows = [x.split("\t") for x in TABLE.read_text(encoding="utf-8").splitlines() if "\t" in x] if TABLE.exists() else []
    return {a: b for a, b in rows}


def fill(text, values):
    """# là giá trị kế tiếp, {n} là giá trị thứ n, {day} gộp ngày/tháng thành "31 Dec"."""
    order = iter(values)

    def put(m):
        if m[1]:
            return values[int(m[1]) - 1]
        if m[0] == "{day}":
            return f"{int(next(order))} {_MONTH[int(next(order)) - 1]}"
        return next(order)
    return _MARK.sub(put, text)


class Translator:
    def __init__(self):
        self.missing = {}

    @staticmethod
    def look(key):
        """Tra bảng; không có thì thử bỏ số đứng đầu (số bước) và dấu câu cuối, rồi gắn lại."""
        t = table()
        if key in t:
            return t[key]
        m = re.fullmatch(r"([#\s]*)(.*?)([;:.,]?)", key)
        for head, body, tail in ((m[1], key[len(m[1]):], ""), ("", m[1] + m[2], m[3]), (m[1], m[2], m[3])):
            if body in t:
                n = head.count("#")
                return head + re.sub(r"\{(\d+)\}", lambda x: f"{{{int(x[1]) + n}}}", t[body]) + tail
        return None

    def sentence(self, key, values, where):
        out = self.look(key)
        if out is None and ACCENT.search(key) and ", " in key:   # danh sách ngắn: dịch từng phần
            parts = key.split(", ")
            if max(len(x.split()) for x in parts) <= 7 and all(self.look(x) is not None or not ACCENT.search(x) for x in parts):
                out = ", ".join(self.look(x) or x for x in parts)
        if out is None:
            if ACCENT.search(key):
                self.missing.setdefault(key, where)
                out = key
            else:
                out = key
        return fill(out, values)

    def chunk(self, text):
        """Một cụm chữ, thẻ ở hai đầu đã bỏ."""
        if not re.search(r"[^\W_]", _INLINE.sub("", text)):
            return text
        m = re.fullmatch(rf"((?:\s|{INLINE})*)(.*?)((?:\s|{INLINE})*)", text, re.S)
        key, values = split(m[2])
        values = [self.tag(v) if v.startswith("<") else v for v in values]
        if key in table():
            out = self.sentence(key, values, m[2])
        else:
            out, used = [], 0
            for s in _SENTENCE.split(key):
                n = s.count("#")
                out.append(self.sentence(s, values[used:used + n], m[2]))
                used += n
            out = " ".join(out)
        if "&amp;" in m[2]:
            out = re.sub(r"&(?![a-z#0-9]+;)", "&amp;", out)
        ends = [re.sub(INLINE, lambda x: self.tag(x[0]), e) for e in (m[1], m[3])]
        return ends[0] + out + ends[1]

    def run(self, text):
        """Một đoạn chữ liền; thẻ đóng sát thẻ mở (nhãn, mục lục) là ranh giới giữa hai cụm."""
        return "".join(self.chunk(x) for x in re.split(r"(?<=>)(?=<(?!/))|(<br\s*/?>)", text) if x)

    def literal(self, m):
        """Chuỗi trong script: JSON của biểu đồ và chữ trong mã trang."""
        raw = m[0]
        quote = raw[0]
        if quote == '"':
            try:
                text = json.loads(raw)
            except ValueError:
                return raw
            if not ACCENT.search(text) and split(text)[0] not in table() and not _PLAIN.fullmatch(text):
                return raw
            new = self.html(text)
            return raw if new == text else json.dumps(new, ensure_ascii="\\u" in raw).replace("</", "<\\/")
        return quote + self.html(raw[1:-1]) + quote if ACCENT.search(raw) else raw

    def script(self, code):
        if "src=" in code[:60]:
            return code.replace("src='plotly.min.js'", "src='../plotly.min.js'")
        code = re.sub(r'"separators":\s*",\."', '"separators":".,"', code).replace("vi-VN", "en-US")
        return re.sub(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|`(?:[^`\\]|\\.)*`', self.literal, code)

    def tag(self, tag):
        return re.sub(r"(?<=\s)(title|aria-label|placeholder|content|alt|data-l|data-label)=(['\"])(.*?)\2",
                      lambda m: f"{m[1]}={m[2]}{self.chunk(m[3]).replace(m[2], '&#39;' if m[2] != chr(34) else '&quot;')}{m[2]}"
                      if re.search(r"\w", m[3]) and "width=" not in m[3] else m[0], tag, flags=re.S)

    def html(self, text):
        out, run = [], ""
        for i, part in enumerate(_PIECE.split(text)):
            if i % 2 == 0 or _INLINE.fullmatch(part):
                run += part if i % 2 == 0 else self.tag(part)
                continue
            out.append(self.run(run))
            run = ""
            out.append(self.script(part) if part.startswith("<script") else part if part.startswith(("<style", "<!--")) else self.tag(part))
        return "".join(out) + self.run(run)


def switch(page, name, english):
    """Gắn nút đổi ngôn ngữ vào thanh điều hướng; nhớ lựa chọn để lần sau mở thẳng bản đó."""
    page = re.sub(r"<script id='lang-go'>.*?</script>|<a id='lang'.*?</a>", "", page, flags=re.S)
    other = f"../{name}" if english else f"en/{name}"
    word, code = ("Tiếng Việt", "vi") if english else ("English", "en")
    go = (f"<script id='lang-go'>try{{if(localStorage.getItem('lang')==='{code}')location.replace('{other}'+location.hash)}}"
          "catch(e){}</script>")
    link = (f"<a id='lang' href='{other}' lang='{code}' onclick=\"try{{localStorage.setItem('lang','{code}')}}catch(e){{}}\">{word}</a>")
    page = page.replace("<head>", "<head>" + go, 1)
    return page.replace("<button type='button' id='theme'>", link + "<button type='button' id='theme'>", 1)


def translate(page):
    t = Translator()
    page = re.sub(r"<script id='lang-go'>.*?</script>|<a id='lang'.*?</a>", "", page, flags=re.S)
    return t.html(page).replace("<html lang='vi'>", "<html lang='en'>", 1), t.missing


def save(path, page):
    """Ghi trang tiếng Việt và bản tiếng Anh cạnh nó. Trả các câu chưa dịch."""
    path = Path(path)
    path.write_text(switch(page, path.name, False), encoding="utf-8")
    out, missing = translate(page)
    (path.parent / "en").mkdir(parents=True, exist_ok=True)
    (path.parent / "en" / path.name).write_text(switch(out, path.name, True), encoding="utf-8")
    if missing:
        print(f"Bản English của {path.name}: {len(missing)} câu chưa dịch, giữ tiếng Việt", flush=True)
    return missing


if __name__ == "__main__":
    for page in sorted(Path(__file__).parent.glob("*.html")):
        for key in save(page, page.read_text(encoding="utf-8")):
            print("   ", key)
