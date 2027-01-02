"""Trang "Đã thử gì": chỉ đọc CSV đã lưu trong report/."""
import re

import pytest

from report import index, style, trials


def test_page_from_saved_results(tmp_path):
    families, versions, picks = trials.load()
    assert sum(f["tried"] for f in families) == 171 and len(versions) == 14 and not versions["passed"].any()
    path = trials.build(tmp_path)
    text = path.read_text(encoding="utf-8")
    seen = re.sub(r"<script\b.*?</script>|<style\b.*?</style>|<[^>]*>", " ", text, flags=re.S)
    assert "14 bản" in seen and "0 bản qua" in seen and "không phải khuyến nghị mua bán" in seen
    assert "0,97" in seen and "8,3%" in seen and "70%" in seen
    codes = re.findall(r"\b(V[1-6]|[B-I]\d|D\d\d|DSR|PBO|[B-I]-[0-9a-f]{10}|sp500|khong_moi)\b", seen)
    assert codes == [], codes
    assert all(f["name"] in seen for f in families)


def test_missing_results_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="quant_q1_B"):
        trials.build(tmp_path, tmp_path)


def test_linked_from_other_pages():
    assert trials.PAGE in [name for name, _, _ in style.PAGES]
    assert f"href='{trials.PAGE}'" in index.TRIED
