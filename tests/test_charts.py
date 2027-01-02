"""Bản đồ ô, bảng màu và trang Kiểm thử."""
import numpy as np
import pandas as pd

from report import charts, lab_page


def test_squarify_keeps_area_and_does_not_overlap():
    sizes = sorted(np.random.default_rng(0).random(30), reverse=True)
    boxes = charts.squarify(sizes, 0, 0, 2.1, 1)
    area = np.array([w * h for *_, w, h in boxes])
    assert np.allclose(area, np.array(sizes) / sum(sizes) * 2.1)
    grid = np.zeros((500, 1050))
    for x, y, w, h in boxes:
        assert x >= -1e-9 and y >= -1e-9 and x + w <= 2.1 + 1e-9 and y + h <= 1 + 1e-9
        px, py = (np.arange(1050) + 0.5) / 500, (np.arange(500) + 0.5) / 500
        grid += np.outer((py > y) & (py < y + h), (px > x) & (px < x + w))
    assert grid.max() == 1 and (grid == 0).mean() < 0.02


def test_heatmap_marks_current_cell_and_blanks_missing():
    page = charts.heatmap(pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0]}, index=["x", "y"]), "{:.0f}".format, ("x", "b"))
    assert page.count("class='on'") == 1 and "<td>–</td>" in page


def test_lab_page_builds_from_csv(tmp_path):
    text = lab_page.build(tmp_path).read_text(encoding="utf-8")
    assert "không phải quy luật" in text and ">nan" not in text and "http" not in text.split("<style>")[0]
    assert (tmp_path / "plotly.min.js").exists()
