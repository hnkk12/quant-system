"""Chống nhìn trộm tương lai. `assert_no_lookahead` dùng lại được cho đặc trưng và alpha."""
import numpy as np
import pandas as pd
import pytest

from data.config import load_config
from engine import execution
from engine.backtest import run_backtest
from tests.sample import make_sample

DATE_COLUMNS = ("date", "signal_date", "filed")


def _date_column(df):
    for c in DATE_COLUMNS:
        if c in df.columns:
            return c
    raise ValueError(f"không có cột ngày trong {list(df.columns)}")


def _change_future(df, t, rng, drop):
    future = df[_date_column(df)] > t
    if drop:
        return df[~future].copy()
    out = df.copy()
    for c in out.select_dtypes("number").columns:
        out[c] = out[c].astype(float)
        out.loc[future, c] *= rng.uniform(0.5, 1.5, future.sum())
    return out


def assert_no_lookahead(fn, frames, cutoffs, seed=0):
    """fn(**frames) -> DataFrame hoặc dict DataFrame (có cột date/signal_date).

    Với mỗi t: sửa (nhân ngẫu nhiên mọi cột số) rồi cắt bỏ mọi dòng đầu vào sau t; đầu ra tới t phải y hệt.
    """
    def outputs(inputs, t):
        out = fn(**inputs)
        out = out if isinstance(out, dict) else {"output": out}
        return {k: v[v[_date_column(v)] <= t].reset_index(drop=True) for k, v in out.items()}

    rng = np.random.default_rng(seed)
    for t in pd.DatetimeIndex(cutoffs):
        expected = outputs(frames, t)
        for drop in (False, True):
            got = outputs({k: _change_future(v, t, rng, drop) for k, v in frames.items()}, t)
            for name, df in expected.items():
                pd.testing.assert_frame_equal(got[name], df, check_exact=True, obj=f"{name} tới {t.date()}")


def engine(weights, prices, capital=5e8):
    # vốn lớn để trần ADV và impact có tác dụng
    r = run_backtest(weights, prices, load_config("costs"), capital)
    return {"equity": r.equity, "trades": r.trades, "costs": r.costs, "positions": r.positions}


def scenario():
    prices = make_sample(end="2023-06-30")["stocks_prices"]
    prices = prices[~((prices["symbol"] == "FAKEC") & (prices["date"] > "2022-10-14"))]  # hủy niêm yết
    rng = np.random.default_rng(2)
    signals = pd.date_range("2022-01-31", "2023-05-31", freq="ME")
    weights = pd.DataFrame([(d, s, rng.uniform(0, 0.16)) for d in signals
                            for s in ["FAKEA", "FAKEB", "FAKEC", "FAKED"]],
                           columns=["signal_date", "symbol", "weight"])
    days = prices["date"].drop_duplicates().sort_values()
    after_signal = [days[days > d].iloc[0] for d in signals[:4]]
    cutoffs = [*signals[:4], *after_signal, "2022-10-14", "2022-10-21", *days.sample(10, random_state=3)]
    return {"weights": weights, "prices": prices}, cutoffs


def test_scenario_covers_hard_cases():
    frames, _ = scenario()
    r = engine(**frames)
    assert {"partial", "filled"} <= set(r["trades"]["status"])
    assert {"buy", "sell"} <= set(r["trades"]["side"])
    assert r["positions"].query("symbol == 'FAKEC'")["date"].max() < pd.Timestamp("2022-11-01")


def test_engine_no_lookahead():
    frames, cutoffs = scenario()
    assert_no_lookahead(engine, frames, cutoffs)


def test_catches_full_sample_liquidity(monkeypatch):
    """Engine cố ý gian lận: ADV và sigma tính trên toàn bộ chuỗi giá."""
    real = execution.liquidity

    def peeking(prices, window):
        out = real(prices, window)
        for c in ("adv", "sigma"):
            out[c] = out.groupby("symbol")[c].transform("mean")
        return out

    monkeypatch.setattr(execution, "liquidity", peeking)
    frames, cutoffs = scenario()
    with pytest.raises(AssertionError):
        assert_no_lookahead(engine, frames, cutoffs)


def test_catches_next_day_price():
    """Engine cố ý gian lận: định cỡ và định giá bằng adj_close của phiên sau."""
    def peeking(weights, prices):
        p = prices.copy()
        p["adj_close"] = p.groupby("symbol")["adj_close"].shift(-1).fillna(p["adj_close"])
        return engine(weights, p)

    frames, cutoffs = scenario()
    with pytest.raises(AssertionError):
        assert_no_lookahead(peeking, frames, cutoffs)
