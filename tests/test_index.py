"""Trang tóm tắt và khung chung của các trang report."""
import pandas as pd

from report import holdout, index, style


def fake_results():
    ids = ["sp500", "ridge_optimize", "formula_equal", "btc", "C2", "6040", "P2"]
    after = pd.DataFrame({"total_return": 0.1, "max_drawdown": 0.2, "diff_low": -0.5, "diff_high": 0.7}, index=ids)
    equity = pd.DataFrame(10000.0, index=pd.bdate_range("2025-01-01", periods=5), columns=ids)
    table = pd.DataFrame({"cagr": 0.1, "max_drawdown": 0.3}, index=ids)
    return after, equity, {group: table for group in index.GROUPS}


def test_index_page(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "load", fake_results)
    text = index.build(tmp_path).read_text(encoding="utf-8")
    assert "không phải khuyến nghị mua bán" in text
    assert all(f"href='{name}'" in text for name, _, _ in style.PAGES)
    assert "(chưa tạo trên máy này)" in text
    assert "lgbm" not in text.split("<script")[0] and "ridge_optimize" not in text.split("<body>")[1].split("<script")[0]


def test_labels_hide_internal_codes():
    assert style.label("lgbm_inverse_vol") == "Học máy LightGBM, chia theo biến động"
    assert style.label("C2: cân thứ Ba") == "BTC + ETH, lọc 200 ngày: cân thứ Ba"
    assert style.label("khác", "giữ nguyên") == "giữ nguyên"
    assert len(set(style.NAMES.values())) == len(style.NAMES)


def test_rerender_does_not_touch_ledger(tmp_path, monkeypatch):
    ledger = tmp_path / "runs.csv"
    meta = {"time": "t", "commit": "c", "dirty": "False", "config": "h", "reason": "", "run": "1",
            "status": "xong", "folder": "01", "rf_to": "30/10/2026"}
    pd.DataFrame([meta]).to_csv(ledger, index=False)
    (tmp_path / "01").mkdir()
    rows = [{"group": "stocks", "id": i, "label": i, "from": "2025-01-01", "to": "2025-01-07", "benchmark": i == "sp500",
             **{c: 0.1 for c in holdout.COLUMNS if c != "label"}} for i in ("sp500", "formula_equal")]
    pd.DataFrame(rows).to_csv(tmp_path / "01" / "holdout.csv", index=False)
    pd.DataFrame(10000.0, index=pd.bdate_range("2025-01-01", periods=5),
                 columns=["sp500", "formula_equal"]).rename_axis("date").to_csv(tmp_path / "01" / "equity.csv")
    monkeypatch.setattr(holdout, "ledger_path", lambda: ledger)
    before = ledger.read_bytes()
    path = holdout.rerender(tmp_path / "out")
    assert "Công thức gốc, chia đều" in path.read_text(encoding="utf-8")
    assert ledger.read_bytes() == before
