"""Trường hợp biết trước đáp án."""
import numpy as np
import pandas as pd
import pytest

from engine.types import BacktestResult
from evaluation.attribution import FACTORS, contributions, factor_regression
from evaluation.statistics import bootstrap_sharpe, deflated_sharpe, log_trials, pbo

D = pd.bdate_range("2018-01-01", periods=1000)


def noise(seed, n=20):
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.01, (len(D), n)), index=D)


def test_pbo_noise_is_half_and_real_edge_is_found():
    values = [pbo(noise(s), splits=10)["pbo"] for s in range(20)]
    assert 0.35 < np.mean(values) < 0.65
    edge = noise(0)
    edge[0] += 0.003
    assert pbo(edge, splits=10) == {"pbo": 0.0, "combinations": 252}


def test_deflated_sharpe():
    r = noise(1, 100)
    sharpes = r.mean() / r.std() * np.sqrt(252)
    best = deflated_sharpe(r[sharpes.idxmax()], sharpes, 252)
    assert best["n_trials"] == 100 and best["sr0"] > 0.8 and best["dsr"] < 0.95
    assert deflated_sharpe(r[0] + 0.002, sharpes, 252)["dsr"] > 0.99
    # thử càng nhiều thì càng bị trừ
    assert deflated_sharpe(r[0] + 0.001, sharpes, 252, 1000)["dsr"] < deflated_sharpe(r[0] + 0.001, sharpes, 252, 5)["dsr"]


def test_bootstrap():
    base = noise(2, 1)[0]
    same = bootstrap_sharpe(base, 252, base)
    assert same["diff"] == same["diff_low"] == same["diff_high"] == 0
    assert same["low"] < same["sharpe"] < same["high"]
    better = bootstrap_sharpe(base + 0.003, 252, base)
    assert better["diff_low"] > 0 and better["p_diff_le_0"] == 0


def test_factor_regression_recovers_known_loadings():
    rng = np.random.default_rng(3)
    f = pd.DataFrame({c: rng.normal(0, 0.01, len(D)) for c in FACTORS}).assign(date=D, rf=0.0001)
    r = pd.Series(0.0001 + 0.0002 + 1.2 * f["mkt_rf"] - 0.5 * f["mom"] + rng.normal(0, 0.001, len(D)))
    r.index = D
    table, info = factor_regression(r, f)
    assert table.loc["mkt_rf", "coef"] == pytest.approx(1.2, abs=0.02)
    assert table.loc["mom", "coef"] == pytest.approx(-0.5, abs=0.02)
    assert info["alpha_year"] == pytest.approx(0.0002 * 252, abs=0.02) and info["t_alpha"] > 3


def test_contributions_sum_to_pnl():
    from engine.backtest import run_backtest
    from tests.test_engine import bars, check_invariants, costs, weights
    prices = pd.concat([bars("A", [10, 10, 12, 12, 15]), bars("B", [20, 20, 18, 18, 18])])
    r = run_backtest(weights((0, "A", 0.5), (0, "B", 0.5), (2, "A", 0.9)), prices,
                     costs(commission_bps=50), 1000)
    check_invariants(r)
    assert isinstance(r, BacktestResult)
    by_symbol, by_sector = contributions(r, {"A": "x", "B": "y"})
    assert by_symbol.sum() == pytest.approx(r.equity["equity"].iloc[-1] - 1000)
    assert by_sector["x"] == pytest.approx(by_symbol["A"])


def test_log_trials_does_not_double_count(tmp_path):
    row = {"stage": "s", "market": "stocks", "name": "a", "config": "x1", "sharpe": 1.0, "cagr": 0.1,
           "max_drawdown": 0.2}
    path = tmp_path / "experiments.csv"
    log_trials(path, [row])
    out = log_trials(path, [{**row, "sharpe": 2.0}, {**row, "name": "b"}])
    assert len(out) == 2 and out.set_index("name").loc["a", "sharpe"] == 2.0
