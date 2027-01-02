"""watchlist, paper, monitor trên số liệu nhỏ tự dựng."""
import numpy as np
import pandas as pd
import pytest

from engine.types import CASH
from monitor import alerts, drift, paper, strategy
from report import watchlist


def test_missed_periods_skips_weekend_and_holiday():
    # thứ Năm 24/12/2026, dữ liệu tới thứ Tư: chưa thiếu phiên nào
    assert alerts.missed_periods("stocks", "2026-12-23", "2026-12-24") == 0
    # sau Giáng sinh (nghỉ 25/12) và cuối tuần: chỉ thiếu phiên 24/12
    assert alerts.missed_periods("stocks", "2026-12-23", "2026-12-28") == 1
    assert alerts.missed_periods("crypto", "2026-12-23", "2026-12-28") == 4


def test_stale_alert_stops():
    assert alerts.stale("stocks", "2026-12-23", pd.Timestamp("2026-12-28")) == []
    found = alerts.stale("crypto", "2026-12-20", pd.Timestamp("2026-12-28"))
    assert found and found[0].stop


def test_drawdown_alert():
    equity = pd.Series([100.0, 120.0, 60.0])
    assert alerts.drawdown_alert("stocks", equity)[0].stop
    assert alerts.drawdown_alert("stocks", pd.Series([100.0, 90.0])) == []
    assert alerts.drawdown_alert("stocks", None) == []


def test_psi():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert drift.psi(a, pd.Series(rng.normal(size=1000))) < 0.05
    assert drift.psi(a, pd.Series(rng.normal(2, 1, 1000))) > 0.25


def _prices(days):
    dates = pd.bdate_range("2026-01-01", periods=days)
    return pd.DataFrame([(d, s, p, p, p, p, p, 1e7) for s, p in (("AAA", 50.0), ("BBB", 20.0)) for d in dates],
                        columns=["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"])


def _state(prices, weights, stop=False):
    return {"prices": prices, "weights": weights, "stop": stop, "signal_date": prices["date"].max()}


def test_paper_twice_same_day_no_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(paper.pipeline, "cash_rate", lambda market, dates: None)
    state = _state(_prices(80), {"AAA": 0.5, "BBB": 0.5})
    first = paper.run_market("stocks", state)
    files = {p.name: p.read_text() for p in paper.folder("stocks").iterdir()}
    paper.run_market("stocks", state)
    assert files == {p.name: p.read_text() for p in paper.folder("stocks").iterdir()}
    assert len(first["orders"]) == 2 and first["trades"].empty

    # có phiên mới: lệnh khớp, không thêm tín hiệu vì danh mục chiến lược chưa đổi
    later = _prices(83)
    state = {**state, "prices": later}
    done = paper.run_market("stocks", state)
    assert len(done["trades"]) == 2 and len(paper.read_signals("stocks")) == 2


def test_paper_stop_adds_no_portfolio(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "data_dir", lambda: tmp_path)
    assert paper.run_market("stocks", _state(_prices(80), {"AAA": 1.0}, stop=True)) is None
    assert not paper.folder("stocks").exists()


def test_signal_cash_row():
    signals = paper.add_signal(pd.DataFrame(columns=paper.SIGNAL_COLUMNS), {},
                               pd.Timestamp("2026-12-20"), pd.Timestamp("2026-12-22"), "trend")
    assert list(signals["symbol"]) == [CASH]


def test_stopped_page_shows_reason_and_no_weights():
    state = {"stop": True, "alerts": [alerts.Alert("stocks", "dữ liệu cũ", "thiếu 9 phiên", True)],
             "weights": {"AAA": 1.0}}
    html = watchlist.portfolio_html(state)
    assert "Không xuất danh mục mới" in html and "thiếu 9 phiên" in html and "AAA" not in html


def test_page_is_offline_and_states_disclaimer(tmp_path):
    text = watchlist.render({"stocks": "a", "crypto": "b"}, tmp_path / "w.html").read_text(encoding="utf-8")
    assert "không phải khuyến nghị mua bán" in text and "http" not in text and "viewport" in text


@pytest.mark.parametrize("market", strategy.MARKETS)
def test_active_model_is_valid(market):
    assert strategy.spec(market)["name"] in ("goc", "ml", "benchmark", "trend")
    assert strategy.describe(market)


def test_model_change_same_day_replaces_unfilled_signal():
    day = pd.Timestamp("2026-12-22")
    first = paper.add_signal(pd.DataFrame(columns=paper.SIGNAL_COLUMNS), {"AAA": 1.0}, day, day, "ml:lgbm")
    second = paper.add_signal(first, {"BBB": 1.0}, day, day, "ml:ridge")
    assert list(second["symbol"]) == ["BBB"]
    assert paper.add_signal(second, {"BBB": 1.0}, day, day, "ml:ridge").equals(second)


def test_holdout_sentence_matches_active_model(tmp_path, monkeypatch):
    csv = tmp_path / "holdout.csv"
    csv.write_text("group,id,from,to,total_return,diff_low,diff_high,max_drawdown,benchmark\n"
                   "stocks,sp500,2024-12-23,2026-12-21,0.26,,,0.19,True\n"
                   "stocks,ridge_optimize,2024-12-23,2026-12-22,0.09,-1.5,0.4,0.17,False\n", encoding="utf-8")
    monkeypatch.setattr(strategy, "spec", lambda m: {"name": "ml", "model": "ridge", "method": "optimize"})
    text = watchlist.holdout_sentence("stocks", csv)
    assert "THUA mốc" in text and "+9.0%" in text and "may rủi" in text
    monkeypatch.setattr(strategy, "spec", lambda m: {"name": "ml", "model": "ridge", "method": "equal"})
    assert "không nằm trong danh sách" in watchlist.holdout_sentence("stocks", csv)
    assert watchlist.holdout_sentence("stocks", tmp_path / "none.csv") == ""
