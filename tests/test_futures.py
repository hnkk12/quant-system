"""Funding và thanh lý khớp tính tay (engine/VI_DU_TINH_TAY.md, ví dụ 4 và 5)."""
import numpy as np
import pandas as pd
import pytest

from data.config import load_config
from engine.backtest import run_backtest
from engine.futures import liquidation_price, perp_stats

D = pd.date_range("2023-01-01", periods=4)


def bars(high=None, low=None, open_=(100, 100, 100, 100), close=(100, 110, 100, 100)):
    close, open_ = np.array(close, float), np.array(open_, float)
    return pd.DataFrame({"date": D, "symbol": "A", "open": open_,
                         "high": np.array(high, float) if high else np.maximum(open_, close),
                         "low": np.array(low, float) if low else np.minimum(open_, close),
                         "close": close, "adj_close": close, "volume": 1e9})


def funding(*events):
    time = pd.to_datetime([t for t, _ in events])
    return pd.DataFrame({"time": time, "date": time.normalize(), "symbol": "A", "funding_rate": [r for _, r in events]})


NONE = funding(("2022-01-01 00:00", 0.0))


def costs():
    cfg = load_config("costs")
    cfg["crypto_futures"].update(commission_bps=0, half_spread_bps=0, impact_coef=0, liquidation_fee_bps=50,
                                 maintenance_margin=0.01)
    return cfg


def run(weight, prices, fund=NONE, leverage=1, cfg=None):
    w = pd.DataFrame({"signal_date": [D[0]], "symbol": ["A"], "weight": [weight]})
    return run_backtest(w, prices, cfg or costs(), 1000, market="crypto_futures", funding=fund, leverage=leverage)


def test_long_2x_funding_then_liquidation():
    r = run(0.5, bars(low=(100, 100, 50, 100)), funding(("2023-01-02 08:00", 0.01)), leverage=2)
    assert liquidation_price(10, 100, 490, 0.01) == pytest.approx(51.515151515152)
    np.testing.assert_allclose(r.equity["equity"], [1000, 1090, 502.575757575758, 502.575757575758])
    assert r.costs["funding"].sum() == pytest.approx(10)
    assert list(r.trades["status"]) == ["filled", "liquidated"]
    assert r.trades["price"].iloc[-1] == pytest.approx(51.515151515152)


def test_short_receives_funding_then_liquidation():
    r = run(-0.5, bars(high=(100, 110, 250, 100), close=(100, 90, 100, 100)), funding(("2023-01-02 16:00", 0.01)))
    np.testing.assert_allclose(r.equity["equity"], [1000, 1055, 504.975247524752, 504.975247524752])
    assert r.costs["funding"].sum() == pytest.approx(-5)
    assert r.positions["qty"].iloc[0] == pytest.approx(-5)


def test_midnight_funding_applies_to_previous_position_only():
    fund = funding(("2023-01-02 00:00", 0.01), ("2023-01-03 00:00", 0.01))
    r = run(1.0, bars(close=(100, 100, 100, 100)), fund)
    np.testing.assert_allclose(r.equity["equity"], [1000, 1000, 990, 990])


def test_gap_through_liquidation_loses_margin_only():
    r = run(0.5, bars(open_=(100, 100, 30, 30), close=(100, 100, 30, 30)), leverage=2)
    np.testing.assert_allclose(r.equity["equity"], [1000, 1000, 500, 500])
    assert r.trades["price"].iloc[-1] == pytest.approx(50)  # giá phá sản


def test_1x_long_never_liquidated_and_costs_scale_position():
    cfg = load_config("costs")
    r = run(1.0, bars(low=(100, 100, 2, 100)), cfg=cfg)
    assert "liquidated" not in set(r.trades["status"])
    assert r.equity["cash"].iloc[1] >= 0 and r.equity["gross_exposure"].iloc[1] <= 1.11


def test_limits_on_weights():
    with pytest.raises(ValueError):
        run(-0.6, bars())
    with pytest.raises(ValueError):
        run(1.2, bars())


def test_perp_stats():
    p = bars()
    stock = p.assign(symbol="AA", close=p["close"] / 1.01)
    out = perp_stats(p, funding(("2023-01-01 00:00", 0.001), ("2023-01-02 00:00", 0.001)), stock, {"A": "AA"})
    assert out["mean_gap"].iloc[0] == pytest.approx(0.01)
    assert out["funding_per_year"].iloc[0] == pytest.approx(0.365)
