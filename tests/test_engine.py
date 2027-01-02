"""Kịch bản tính tay: xem engine/VI_DU_TINH_TAY.md. Số kỳ vọng gõ từ phép tính đó, không lấy từ output."""
import numpy as np
import pandas as pd
import pytest

from data.config import load_config
from engine.backtest import run_backtest, save_result
from engine.costs import scale_costs, trade_costs
from engine.types import COST_COLUMNS, EQUITY_COLUMNS, POSITION_COLUMNS, TRADE_COLUMNS

D = pd.bdate_range("2023-01-02", periods=12)


def bars(symbol, close, open_=None, adj=None, volume=1e6, dates=D):
    n = len(close)
    close = np.array(close, dtype=float)
    open_ = close if open_ is None else np.array(open_, dtype=float)
    return pd.DataFrame({"date": dates[:n], "symbol": symbol, "open": open_, "high": np.maximum(open_, close),
                         "low": np.minimum(open_, close), "close": close,
                         "adj_close": close if adj is None else np.array(adj, dtype=float),
                         "volume": np.broadcast_to(np.array(volume, dtype=float), n)})


def weights(*rows):
    return pd.DataFrame([(D[i], s, w) for i, s, w in rows], columns=["signal_date", "symbol", "weight"])


def costs(part=0.5, **section):
    base = {"commission_bps": 0, "half_spread_bps": 0, "impact_coef": 0, "settlement_days": 0, **section}
    return {"max_adv_participation": part, "adv_window_days": 20, "fractional_shares": True,
            "stocks": base, "crypto_spot": dict(base)}


def check_invariants(r):
    value = r.positions.groupby("date")["value"].sum().reindex(r.equity["date"], fill_value=0)
    np.testing.assert_allclose(r.equity["cash"].to_numpy() + value.to_numpy(), r.equity["equity"], rtol=1e-12)
    assert (r.equity["cash"] >= -1e-6).all()
    assert (r.positions["qty"] > 0).all()
    parts = r.costs[["commission", "tax", "spread", "impact", "funding"]].sum().sum()
    assert parts == pytest.approx(r.trades["cost"].sum())
    assert list(r.equity) == EQUITY_COLUMNS and list(r.trades) == TRADE_COLUMNS
    assert list(r.costs) == COST_COLUMNS and list(r.positions) == POSITION_COLUMNS


def test_example_1_stocks_costs_t_plus_1():
    prices = pd.concat([bars("A", [100, 110, 110, 110, 110], [100, 100, 110, 110, 110]),
                        bars("B", [50, 50, 50, 50, 55], [50, 50, 50, 50, 50])])
    cfg = costs(commission_bps=10, half_spread_bps=10, sec_fee_sell_bps=5, taf_sell_per_share_usd=0.01,
                settlement_days=1, buy_with_unsettled=False)
    r = run_backtest(weights((0, "A", 1.0), (1, "B", 1.0)), prices, cfg, 10000)
    check_invariants(r)
    t = r.trades
    assert list(zip(t["date"], t["symbol"], t["side"], t["status"])) == [
        (D[1], "A", "buy", "filled"), (D[2], "A", "sell", "filled"), (D[3], "B", "buy", "filled")]
    np.testing.assert_allclose(t["notional"], [9980.039920159681, 10978.043912175649, 10927.745307787618])
    np.testing.assert_allclose(t["qty"], [99.800399201597, 99.800399201597, 218.554906155752])
    np.testing.assert_allclose(t["cost"], [19.960079840319, 28.443113772455, 21.855490615575])
    np.testing.assert_allclose(r.equity["equity"], [10000, 10978.043912175649, 10949.600798403194,
                                                    10927.745307787618, 12020.519838566380])
    np.testing.assert_allclose(r.equity["cash"], [10000, 0, 10949.600798403194, 0, 0], atol=1e-6)
    assert r.costs["tax"].iloc[1] == pytest.approx(6.487025948104)


def test_example_1b_buy_with_unsettled_cash():
    prices = pd.concat([bars("A", [100, 110, 110, 110, 110], [100, 100, 110, 110, 110]),
                        bars("B", [50, 50, 50, 50, 55], [50, 50, 50, 50, 50])])
    cfg = costs(commission_bps=10, half_spread_bps=10, sec_fee_sell_bps=5, taf_sell_per_share_usd=0.01,
                settlement_days=1, buy_with_unsettled=True)
    r = run_backtest(weights((0, "A", 1.0), (1, "B", 1.0)), prices, cfg, 10000)
    check_invariants(r)
    assert list(r.trades["date"]) == [D[1], D[2], D[2]]
    np.testing.assert_allclose(r.trades["notional"], [9980.039920159681, 10978.043912175649, 10927.745307787618])
    np.testing.assert_allclose(r.equity["equity"], [10000, 10978.043912175649, 10927.745307787618,
                                                    10927.745307787618, 12020.519838566380])
    np.testing.assert_allclose(r.equity["cash"], [10000, 0, 0, 0, 0], atol=1e-6)


def test_shortfall_over_tolerance_is_partial():
    # bán A gap xuống 10% ở open: tiền chỉ đủ 90% lệnh mua B
    prices = pd.concat([bars("A", [10, 10, 9, 9], [10, 10, 9, 9]), bars("B", [10] * 4)])
    r = run_backtest(weights((0, "A", 1.0), (1, "B", 1.0)), prices, costs(settlement_days=1), 1000)
    buy = r.trades.iloc[-1]
    assert (buy["date"], buy["status"], buy["notional"]) == (D[2], "partial", pytest.approx(900))


def test_delist_haircut():
    prices = pd.concat([bars("A", [10, 10, 8]), bars("B", [5] * 10)])
    cfg = {**costs(), "delist_haircut": 0.3}
    r = run_backtest(weights((0, "A", 1.0)), prices, cfg, 1000, delist_after=3)
    check_invariants(r)
    assert r.trades["price"].iloc[-1] == pytest.approx(5.6)
    assert r.equity["equity"].iloc[-1] == pytest.approx(560)  # 100 cp x 8 x 0,7


def test_example_2_impact_and_adv_cap():
    close = [100, 101, 99.99, 99.99, 99.99, 90]
    prices = bars("X", close, [100, 101, 99.99, 99.99, 100, 90], volume=[1e5 / c for c in close])
    cfg = costs(part=0.05, commission_bps=10, impact_coef=0.1)
    r = run_backtest(weights((3, "X", 1.0), (4, "CASH", 0.0)), prices, cfg, 10000, market="crypto_spot")
    check_invariants(r)
    t = r.trades
    assert list(t["status"]) == ["partial", "filled"]  # partial vì trần ADV
    np.testing.assert_allclose(t["notional"], [5000, 4500])
    np.testing.assert_allclose(r.costs["impact"], [1.118033988750, 0.779422863406])
    np.testing.assert_allclose(r.costs["commission"], [5, 4.5])
    np.testing.assert_allclose(r.equity["equity"], [10000, 9993.381966011250, 9488.602543147844])


def test_example_3_zero_cost():
    prices = pd.concat([bars("A", [10, 12, 15, 15]), bars("B", [20, 20, 10, 30])])
    r = run_backtest(weights((0, "A", 0.5), (0, "B", 0.25)), prices, costs(), 1000)
    check_invariants(r)
    # mua ở open d1: A 500/12, B 250/20; tiền còn 250
    np.testing.assert_allclose(r.equity["equity"], [1000, 1000, 250 + 500 / 12 * 15 + 125,
                                                    250 + 500 / 12 * 15 + 375])


def test_dividend_and_split_no_fake_profit():
    # cổ tức: close giảm 2 ở d2 nhưng adj_close phẳng; tách: dữ liệu đã điều chỉnh nên phẳng
    prices = pd.concat([bars("DIV", [100, 100, 98, 98, 98], adj=[98] * 5),
                        bars("SPL", [50] * 5, volume=[1e6, 1e6, 2e6, 2e6, 2e6])])
    r = run_backtest(weights((0, "DIV", 0.5), (0, "SPL", 0.5), (2, "DIV", 0.5), (2, "SPL", 0.5)),
                     prices, costs(), 10000)
    check_invariants(r)
    np.testing.assert_allclose(r.equity["equity"], 10000)
    assert len(r.trades) == 2


def test_sell_partial_and_exit_only_what_is_held():
    prices = bars("A", [10, 10, 20, 20, 20])
    r = run_backtest(weights((0, "A", 1.0), (2, "A", 0.5)), prices, costs(), 1000)
    sell = r.trades.iloc[1]
    assert (sell["side"], sell["qty"]) == ("sell", pytest.approx(50))
    np.testing.assert_allclose(r.equity["equity"], [1000, 1000, 2000, 2000, 2000])


def test_delisted_holding_liquidated_at_last_adj_close():
    prices = pd.concat([bars("A", [10, 10, 8]), bars("B", [5] * 10)])
    r = run_backtest(weights((0, "A", 1.0)), prices, costs(commission_bps=100, impact_coef=0.1), 1010,
                     delist_after=3)
    check_invariants(r)
    last = r.trades.iloc[-1]
    assert (last["date"], last["side"], last["price"], last["status"]) == (D[5], "sell", 8, "filled")
    assert r.costs["impact"].iloc[-1] == 0
    assert r.positions["date"].max() == D[4]
    assert r.equity["equity"].iloc[-1] == pytest.approx(800 - 8)  # mua 100 cp, bán 800, phí 1%


def test_missing_open_waits_then_expires():
    a = bars("A", [10] * 10)
    b = bars("B", [10] * 10)
    a.loc[a["date"].isin(D[1:3]), "open"] = np.nan  # A mở lại ở d3
    b.loc[b["date"] >= D[1], "open"] = np.nan        # B không bao giờ có open
    r = run_backtest(weights((0, "A", 0.5), (0, "B", 0.5), (0, "NODATA", 0.0)), pd.concat([a, b]),
                     costs(), 1000)
    got = {(row.symbol, row.status): row.date for row in r.trades.itertuples()}
    assert got == {("A", "filled"): D[3], ("B", "rejected"): D[5]}
    assert (r.trades.loc[r.trades["status"] == "rejected", ["qty", "notional", "cost"]] == 0).all().all()


def test_unknown_symbol_rejected_and_cash_row_sells_all():
    prices = bars("A", [10] * 6)
    r = run_backtest(weights((0, "A", 0.5), (0, "ZZZ", 0.5), (2, "CASH", 0.0)), prices, costs(), 1000)
    assert list(r.trades["status"]) == ["rejected", "filled", "filled"]
    assert r.equity["gross_exposure"].iloc[-1] == 0


def test_sell_over_adv_cap_is_partial_and_rest_cancelled():
    prices = bars("A", [10] * 6, volume=[1000, 1000, 100, 100, 100, 100])
    r = run_backtest(weights((0, "A", 1.0), (3, "CASH", 0.0)), prices, costs(part=0.1), 1000)
    check_invariants(r)
    buy, sell = r.trades.iloc[0], r.trades.iloc[1]
    assert buy["notional"] == pytest.approx(1000)
    assert sell["status"] == "partial"
    assert sell["notional"] == pytest.approx(0.1 * (1000 * 10 * 2 + 100 * 10 * 2) / 4)  # ADV tới d3 = 5500
    assert r.equity["gross_exposure"].iloc[-1] == pytest.approx((1000 - 550) / 1000)


def test_stress_multiplier():
    cfg = load_config("costs")
    double = scale_costs(cfg, cfg["stress_multiplier"])
    assert cfg["stocks"]["half_spread_bps"] == 3 and double["stocks"]["half_spread_bps"] == 6
    for side in ("buy", "sell"):
        one = trade_costs(cfg["stocks"], side, 1e4, 100, 1e6, 0.02)
        two = trade_costs(double["stocks"], side, 1e4, 100, 1e6, 0.02)
        assert sum(two.values()) == pytest.approx(2 * sum(one.values()))


def test_invalid_input():
    prices = bars("A", [10] * 3)
    for bad in [weights((0, "A", -0.1)), weights((0, "A", 0.7), (0, "B", 0.7)),
                weights((0, "A", 0.1), (0, "A", 0.1))]:
        with pytest.raises(ValueError):
            run_backtest(bad, prices, costs())
    with pytest.raises(ValueError):
        run_backtest(weights((0, "A", 1)), prices, costs(), market="crypto_futures")


@pytest.mark.parametrize("market,table", [("stocks", "stocks_prices"), ("crypto_spot", "crypto_spot")])
def test_invariants_on_sample(sample_dir, sample, market, table):
    prices = sample[table]
    rng = np.random.default_rng(1)
    rows = []
    for d in pd.date_range("2022-02-28", "2024-11-30", freq="ME"):
        w = rng.dirichlet(np.ones(3))
        rows += [(d, s, x) for s, x in zip(rng.choice(prices["symbol"].unique(), 3, replace=False), w)]
    w = pd.DataFrame(rows, columns=["signal_date", "symbol", "weight"])
    for capital in (1e4, 5e8):  # vốn lớn để chạm trần ADV
        r = run_backtest(w, prices, load_config("costs"), capital, market=market)
        check_invariants(r)
        assert len(r.trades) > 50 and r.equity["date"].is_unique
    path = save_result(r, "test")
    assert path.parent.parent.parent == sample_dir
    pd.testing.assert_frame_equal(pd.read_parquet(path / "trades.parquet"), r.trades, check_dtype=False)
