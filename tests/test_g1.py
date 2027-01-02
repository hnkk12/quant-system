"""G1: vốn hóa thiếu, mạng hỏng, cổng mất mã, số cổ phiếu nhiều hạng."""
import pandas as pd
import pytest

from data import class_shares, download, fetch, fundamentals, quality, update


def _yahoo(symbols_with_data):
    """yf.download giả: chỉ các mã trong danh sách có dữ liệu."""
    def fake(batch, **kw):
        dates = pd.date_range("2024-01-02", periods=3)
        columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        frames = {s: pd.DataFrame(1.0, index=dates, columns=columns) for s in batch if s in symbols_with_data}
        return pd.concat(frames, axis=1) if frames else pd.DataFrame(columns=pd.MultiIndex.from_arrays([[], []]))
    return fake


def _setup(tmp_path, monkeypatch, have):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(download.yf, "set_tz_cache_location", lambda p: None)
    folder = tmp_path / "raw" / "yfinance"
    folder.mkdir(parents=True)
    for s in have:
        (folder / f"{s}.parquet").write_bytes(b"old")
    return folder


def test_outage_keeps_files_and_writes_no_markers(tmp_path, monkeypatch):
    folder = _setup(tmp_path, monkeypatch, ["AAA"])
    monkeypatch.setattr(download.yf, "download", _yahoo([]))
    with pytest.raises(RuntimeError, match="Không kết nối được Yahoo"):
        download.yahoo_history(["AAA", "BBB"])
    assert (folder / "AAA.parquet").read_bytes() == b"old" and not list(folder.glob("*.none"))


def test_partial_failure_keeps_old_file(tmp_path, monkeypatch):
    folder = _setup(tmp_path, monkeypatch, ["BBB"])
    monkeypatch.setattr(download.yf, "download", _yahoo(["AAA"]))
    download.yahoo_history(["AAA", "BBB", "NEW"])
    assert (folder / "BBB.parquet").read_bytes() == b"old"
    assert [p.name for p in folder.glob("*.none")] == ["NEW.none"]


def test_lost_symbols_keeps_old_table(sample_dir, capsys):
    reviewed = quality.load_reviewed().iloc[0:0]
    old = update.io.read_table("stocks_prices", include_holdout=True)
    smaller = old[old["symbol"] != old["symbol"].iloc[0]]
    assert update._write_guarded(smaller, "stocks_prices", reviewed) == [old["symbol"].iloc[0]]
    assert len(update.io.read_table("stocks_prices", include_holdout=True)) == len(old)


def test_report_only_copied_to_repo_for_real_data(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(update, "ROOT", tmp_path / "repo")
    update.write_report("x")
    assert (tmp_path / "data_quality.md").exists() and not (tmp_path / "repo").exists()


def test_missing_caps_lists_member():
    d = pd.Timestamp
    prices = pd.DataFrame({"date": [d("2024-03-28"), d("2024-03-28"), d("2024-04-02")], "symbol": ["AAA", "BBB", "AAA"]})
    membership = pd.DataFrame({"symbol": ["AAA", "BBB"], "start_date": d("2000-01-01"), "end_date": pd.NaT})
    shares = pd.DataFrame({"symbol": ["AAA"], "period_end": [d("2024-01-31")], "filed": [d("2024-02-10")],
                           "field": ["shares_outstanding"], "value": [1e8]})
    found = quality.missing_caps(shares, membership, prices, "2024-03-01")
    assert list(found["symbol"]) == ["BBB"]


def test_missing_caps_only_blocks_when_big_or_unknown():
    t = pd.Timestamp("2024-03-31")
    caps = pd.DataFrame({"symbol": ["A", "B", "NHO", "GAN"], "date": t, "cap": [300.0, 200.0, 170.0, 190.0]})
    missing = quality.issues([("thiếu vốn hóa", "fundamentals", s, t, "") for s in ["NHO", "GAN", "A", "LA"]])
    bad, minor = quality.split_missing(missing, caps, 2, 0.9)  # mốc: 200 x 0,9 = 180
    assert list(minor["symbol"]) == ["NHO"] and list(bad["symbol"]) == ["GAN", "A", "LA"]
    bad, minor = quality.split_missing(missing, caps, 50, 0.9)  # chưa đủ công ty để biết mốc thì coi là lỗi
    assert minor.empty and len(bad) == 4


def test_cover_sums_classes_with_ratio():
    def fact(member, val):
        return {"tag": class_shares.COVER, "val": val, "start": None, "end": "2024-01-31", "member": member}
    facts = [fact("CommonClassAMember", 10.0), fact("CommonClassBMember", 300.0), fact(None, 310.0)]
    rule = {"method": "cover", "members": {"CommonClassAMember": 1500}}
    assert class_shares.pick(facts, rule, "2023-12-31") == (15300.0, "2024-01-31")


def test_issuer_groups_share_classes(monkeypatch):
    monkeypatch.setattr(fundamentals, "current_ciks", lambda: {"NEW": 9})
    table = fundamentals.issuer_table({"GOOG": {5, 7}, "GOOGL": {7}, "AAA": {3}}, ["AAA", "GOOG", "GOOGL", "NEW"])
    got = table.groupby("symbol")["issuer"].first()
    assert got["GOOG"] == got["GOOGL"] == 5 and got["AAA"] == 3 and got["NEW"] == 9


def test_truncated_history_keeps_full_file(tmp_path, monkeypatch, capsys):
    """Yahoo cắt lịch sử mã vừa hủy niêm yết còn vài ngày: không được ghi đè chuỗi đầy đủ."""
    folder = _setup(tmp_path, monkeypatch, [])
    full = pd.DataFrame({"Close": 1.0}, index=pd.date_range("2020-01-01", "2024-01-02"))
    for s in ("CUT", "OK"):
        (full if s == "CUT" else full.tail(3)).to_parquet(folder / f"{s}.parquet")
    monkeypatch.setattr(download.yf, "download", _yahoo(["CUT", "OK"]))
    download.yahoo_history(["CUT", "OK"])
    assert len(pd.read_parquet(folder / "CUT.parquet")) == len(full)
    assert pd.read_parquet(folder / "OK.parquet").index[-1] == pd.Timestamp("2024-01-04")
    assert "CUT" in capsys.readouterr().out


def test_stub_history_is_treated_as_missing():
    """Yahoo trả 1 dòng cho mã đã hủy niêm yết: bỏ. Mã vừa niêm yết ít dòng thì giữ."""
    day = pd.Series(pd.to_datetime(["2026-10-05"]))
    old, new = pd.Timestamp("2022-04-11"), pd.Timestamp("2026-10-01")
    assert download.is_stub(day, [(old, pd.NaT)])
    assert not download.is_stub(day, [(new, pd.NaT)])
    assert not download.is_stub(pd.Series(pd.date_range("2026-01-01", periods=30)), [(old, pd.NaT)])
