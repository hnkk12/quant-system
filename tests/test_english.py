"""Bản tiếng Anh: số, thẻ, mã trang giữ nguyên; bảng dịch không lệch chỗ trống."""
import re

from report import english


def test_table_placeholders_match():
    for vi, en in english.table().items():
        used = {int(x) for x in re.findall(r"\{(\d+)\}", en)}
        assert used == set(range(1, vi.count("#") + 1)) if used else vi.count("#") == en.replace("{day}", "##").count("#"), vi
        assert not english.ACCENT.search(en), vi


def test_numbers_dates_tags_and_signs():
    page = ("<p>Dữ liệu tới 31/12/2026. Đây là công cụ tính, không phải tư vấn đầu tư cá nhân.</p>"
            "<th>Đóng cửa 31/12</th><td>1.326,73</td><td>-2,5%</td><p>S&amp;P 500 đi 1% thì danh mục thường đi chừng này %</p>")
    out, missing = english.translate(page)
    assert not missing
    assert out == ("<p>Data through 31 Dec 2026. This is a calculation tool, not personal investment advice.</p>"
                   "<th>Close 31 Dec</th><td>1,326.73</td><td>-2.5%</td><p>when the S&amp;P 500 moves 1%, the portfolio usually moves by about this many %</p>")


def test_unknown_sentence_stays_vietnamese_and_is_reported():
    out, missing = english.translate("<p>Câu này chưa ai dịch 5 lần.</p>")
    assert "Câu này chưa ai dịch 5 lần." in out and len(missing) == 1


def test_script_strings():
    out, _ = english.translate("<script>const a={\"x\":\"C\\u00f4ng ngh\\u1ec7\",\"n\":0.25,\"h\":\"%{x:.1%}\"};b='tăng dần';v.toLocaleString('vi-VN')</script>")
    assert out == "<script>const a={\"x\":\"Technology\",\"n\":0.25,\"h\":\"%{x:.1%}\"};b='ascending';v.toLocaleString('en-US')</script>"


def test_save_writes_both_and_is_repeatable(tmp_path):
    page = ("<!DOCTYPE html><html lang='vi'><head></head><body><nav><button type='button' id='theme'>Nền tối</button></nav>"
            "<script src='plotly.min.js'></script></body></html>")
    english.save(tmp_path / "a.html", page)
    first = (tmp_path / "a.html").read_text(encoding="utf-8")
    english.save(tmp_path / "a.html", first)
    assert (tmp_path / "a.html").read_text(encoding="utf-8") == first and first.count("id='lang'") == 1
    en = (tmp_path / "en/a.html").read_text(encoding="utf-8")
    assert "href='../a.html'" in en and "src='../plotly.min.js'" in en and "<html lang='en'>" in en and "Dark mode" in en
