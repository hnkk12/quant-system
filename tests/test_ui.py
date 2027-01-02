"""Lỗi hiển thị tìm được ở vòng G2."""
import pandas as pd

from monitor import paper
from report import style, watchlist


def test_vietnamese_numbers_only_in_text():
    html = ("<td data-v='0.5'>+15.2%</td><p>24,276.25 USD; 10.000 USD; rank IC -0,019; t = -0.29; IC 0.405</p>"
            "<script>var x = 1.5;</script><style>a{margin:.5em 1.5px}</style>")
    out = style.vi(html)
    assert "+15,2%" in out and "24.276,25 USD; 10.000 USD; rank IC -0,019; t = -0,29; IC 0,405" in out
    assert "data-v='0.5'" in out and "var x = 1.5;" in out and "1.5px" in out


def test_empty_equity_counts_as_not_run(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    paper.folder("stocks").mkdir(parents=True)
    (paper.folder("stocks") / "equity.csv").write_text("date,equity,pnl\n")
    assert paper.equity_curve("stocks") is None


def test_paper_keeps_ledger_when_data_is_older(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    out = paper.folder("stocks")
    out.mkdir(parents=True)
    ledger = "signal_date,symbol,weight,source_date,model\n2026-12-22,AAA,1.0,2026-09-30,x\n"
    (out / "signals.csv").write_text(ledger)
    prices = pd.DataFrame({"date": pd.to_datetime(["2026-12-21"]), "symbol": ["AAA"]})
    done = paper.run_market("stocks", {"prices": prices, "stop": False})
    assert "behind" in done and (out / "signals.csv").read_text() == ledger and list(out.iterdir()) == [out / "signals.csv"]


def test_watchlist_table_is_rendered():
    top = pd.DataFrame([{"rank": 1, "symbol": "AAA", "score": 0.5, "momentum": 0.1, "quality": 0.1, "value": 0.1,
                         "mom_1": 0.0, "mom_12": 0.0, "dd6": 0.1, "vol": 0.2, "adv": 1e8, "sector": "X",
                         "weight": 0.1, "flags": [], "reason": "r"}])
    top.attrs["components"] = watchlist.COMPONENTS["stocks"]
    html = watchlist.table_html("stocks", top, False)
    assert "<b>AAA</b>" in html and "<th data-k='rank'" in html and "{" not in html
