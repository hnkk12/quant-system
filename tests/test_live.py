"""Khung giá trực tiếp của watchlist (phần dựng sẵn; phần nối mạng chạy trong trình duyệt)."""
import pandas as pd

from report import live, watchlist


def _prices(symbols, n=300):
    days = pd.date_range("2024-01-01", periods=n)
    return pd.concat([pd.DataFrame({"date": days, "symbol": s, "close": range(1, n + 1), "volume": 1.0})
                      for s in symbols], ignore_index=True)


def test_levels_use_known_closes_and_skip_dead_symbols():
    prices = _prices(["AAA", "OLD"])
    prices = prices[(prices["symbol"] == "AAA") | (prices["date"] < "2024-06-01")]
    out = live.levels(prices, {"AAA": "AAAUSDT", "OLD": "OLDUSDT"})
    assert out["symbol"].tolist() == ["AAA"]
    row = out.iloc[0]
    assert row["close"] == 300 and row["high"] == 300 and row["ma"] == sum(range(101, 301)) / 200


def test_block_lists_missing_symbols_and_page_without_it_stays_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "pairs", lambda market, prices: {"AAA": "AAAUSDT"})
    block = live.html("stocks", _prices(["AAA"]), ["AAA", "ZZZ"])
    assert "data-b='AAAUSDT'" in block and "Không có trên Binance: ZZZ" in block and "/market/stream" in block
    page = watchlist.render({"stocks": block}, tmp_path / "a.html").read_text(encoding="utf-8")
    assert "WebSocket" in page and "data-close='300.0'" in page
    assert "WebSocket" not in watchlist.render({"stocks": "x"}, tmp_path / "b.html").read_text(encoding="utf-8")
