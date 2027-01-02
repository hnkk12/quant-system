"""DỮ LIỆU GIẢ, mốc holdout giả. Không đụng dữ liệu thật."""
import numpy as np
import pandas as pd
import pytest

import run
from alpha import ml
from data import io
from data.config import load_config
from data.io import write_table
from evaluation import statistics
from evaluation.metrics import daily_rf
from features.universe import one_class
from report import holdout
from tests.sample import make_sample

CUT = pd.Timestamp("2024-07-01")
PLANS = [
    {"id": "sp500", "group": "stocks", "kind": "benchmark", "label": "mốc"},
    {"id": "formula_equal", "group": "stocks", "kind": "formula", "method": "equal", "label": "công thức"},
    {"id": "lgbm", "group": "stocks", "kind": "ml", "model": "lgbm", "method": "equal", "label": "ml"},
    {"id": "btc", "group": "crypto", "kind": "benchmark", "label": "btc"},
    {"id": "C2", "group": "crypto", "kind": "trend", "symbols": ["BTCUSDT", "FAKE1USDT"], "label": "c2"},
    {"id": "S4", "group": "stocks", "kind": "plan", "name": "S4", "label": "s4"},
    {"id": "S2", "group": "stocks", "kind": "plan", "name": "S2", "label": "s2"},
    {"id": "C1", "group": "crypto", "kind": "plan", "name": "C1", "label": "c1"},
    {"id": "6040", "group": "mixed", "kind": "mix", "weights": {"sp500": 0.6}, "benchmark": True, "label": "60/40"},
    {"id": "P2", "group": "mixed", "kind": "mix", "risk_parity": ["lgbm", "C2"], "window": 252, "label": "p2"},
]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("QF_WORKERS", "1")
    for name, df in make_sample(start="2021-01-01").items():
        write_table(df, name)
    monkeypatch.setattr(io, "holdout_start", lambda: CUT)
    cfg = {**load_config("strategy")["ml"], "min_train_years": 1, "start": "2022-01-01"}
    return tmp_path, (PLANS, cfg, "hashgia")


def test_holdout_runs_once(fake):
    tmp, settings = fake
    path, table = holdout.run_holdout(out_dir=tmp / "out", settings=settings)
    assert path.exists() and (tmp / "out" / "holdout.csv").exists()
    assert list(table["id"]) == [p["id"] for p in PLANS]
    assert (pd.to_datetime(table["from"]) < CUT).all() and (pd.to_datetime(table["from"]) > CUT - pd.Timedelta(days=7)).all()
    assert (pd.to_datetime(table["to"]) > CUT).all()
    assert table["sharpe_low"].le(table["sharpe_high"]).all()
    first = holdout.read_ledger()
    assert len(first) == 1 and first.loc[0, "status"] == "xong" and first.loc[0, "config"] == "hashgia"

    with pytest.raises(holdout.HoldoutLocked):
        holdout.run_holdout(out_dir=tmp / "out", settings=settings)
    holdout.run_holdout("sửa lỗi giả", out_dir=tmp / "out", settings=settings)
    ledger = holdout.read_ledger()
    assert list(ledger["reason"]) == ["", "sửa lỗi giả"]
    folders = [holdout.ledger_path().parent / f for f in ledger["folder"]]
    assert all((f / "holdout.csv").exists() for f in folders)  # giữ kết quả mọi lần


def test_missing_data_does_not_open_holdout(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        holdout.run_holdout(out_dir=tmp_path, settings=(PLANS, load_config("strategy")["ml"], "x"))
    assert holdout.read_ledger().empty


def test_cli_errors_are_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    for command in ("backtest", "models", "research", "holdout"):
        assert run.main([command]) == 1
        err = capsys.readouterr().err
        assert "QF_DATA_DIR" in err and "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_one_class():
    day = pd.Timestamp("2024-01-31")
    f = pd.DataFrame({"date": day, "symbol": ["GOOG", "GOOGL", "MSFT"], "adv": [1.0, 2.0, 3.0]})
    assert list(one_class(f, {"GOOG": 1, "GOOGL": 1})["symbol"]) == ["GOOGL", "MSFT"]
    assert one_class(f, {}).equals(f)


def test_ledger_keeps_old_numbers_and_refuses_fake_data(tmp_path, monkeypatch):
    row = {"stage": "s", "market": "crypto", "name": "a", "config": "x", "sharpe": 1.0, "cagr": 0.1,
           "max_drawdown": 0.2}
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path / "data"))
    sample = make_sample()
    write_table(sample["crypto_spot"], "crypto_spot")
    path = tmp_path / "experiments.csv"
    statistics.log_trials(path, [row])
    write_table(make_sample(seed=1)["crypto_spot"], "crypto_spot")
    out = statistics.log_trials(path, [{**row, "sharpe": 2.0}])
    stored = pd.read_csv(path)
    assert len(out) == 1 and list(stored["sharpe"]) == [1.0, 2.0] and "chạy lại" in stored["note"].iloc[1]

    monkeypatch.setattr(statistics, "LEDGER", path)
    before = path.read_bytes()
    statistics.log_trials(path, [{**row, "name": "b"}])
    assert path.read_bytes() == before


def test_s7_neutral_to_size():
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(["2022-01-31", "2022-02-28", "2022-03-31", "2022-04-29", "2022-05-31"])
    symbols = [f"FAKE{i:02d}" for i in range(30)]
    f = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]).to_frame(index=False)
    f["sector"] = "Tech"
    f[ml.FEATURES] = rng.normal(size=(len(f), len(ml.FEATURES)))
    f["log_market_cap"] = rng.normal(size=len(f))
    f["mom_1"] = f["log_market_cap"] + 0.1 * rng.normal(size=len(f))
    prices = pd.DataFrame([(d, s, 100 * np.exp(rng.normal())) for d in dates for s in symbols],
                          columns=["date", "symbol", "adj_close"])
    out = ml.make_samples(f, prices, 3, **ml.S7)
    assert out["adv"].isna().all()
    for column in ("mom_1", "label"):
        d = out.assign(size=f["log_market_cap"]).dropna(subset=[column])
        assert max(abs(g[column].corr(g["size"])) for _, g in d.groupby("date")) < 1e-8


def test_rf_carries_last_value_after_factors_end():
    factors = pd.DataFrame({"date": pd.bdate_range("2026-10-01", "2026-10-30"), "rf": 0.00016})
    for days, periods in ((pd.bdate_range("2026-10-28", "2026-12-22"), 252),
                          (pd.date_range("2026-10-28", "2026-12-22"), 365)):
        rate = daily_rf(factors, days, periods)
        assert len(rate) == len(days) and rate.to_numpy() == pytest.approx(0.00016 * 252 / periods)
