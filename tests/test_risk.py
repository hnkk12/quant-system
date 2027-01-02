import numpy as np
import pandas as pd
import pytest

from data.config import load_config
from risk.covariance import covariance, daily_returns
from risk.exposures import betas, exposures
from risk.limits import check_limits
from risk.stress import period_stress, portfolio_returns, shock, var_cvar

D = pd.bdate_range("2023-01-02", periods=300)
LIMITS = load_config("risk")["limits"]


def market(seed=0):
    rng = np.random.default_rng(seed)
    bench = rng.normal(0, 0.01, len(D))
    r = {"A": 2 * bench, "B": bench, "C": rng.normal(0, 0.02, len(D))}
    r = pd.DataFrame(r, index=D)
    return r, pd.Series(bench, index=D)


def test_returns_and_covariance_use_only_past_and_drop_short_history():
    r, _ = market()
    r.loc[D[:250], "C"] = np.nan
    cov = covariance(r, D[260], ["A", "B", "C", "Z"], 100, 50)
    assert list(cov.columns) == ["A", "B"]
    assert (np.linalg.eigvalsh(cov) > 0).all()
    changed = r.copy()
    changed.loc[D[261]:] = 9
    pd.testing.assert_frame_equal(cov, covariance(changed, D[260], ["A", "B", "C", "Z"], 100, 50))
    p = pd.DataFrame({"date": D[:4], "symbol": "A", "adj_close": [10, 11, np.nan, 12]})
    np.testing.assert_allclose(daily_returns(p)["A"], [np.nan, 0.1, np.nan, np.nan])


def test_beta_and_exposures():
    r, bench = market()
    b = betas(r, bench, D[-1], ["A", "B"], 252, 126)
    np.testing.assert_allclose(b[["A", "B"]], [2, 1])
    features = pd.DataFrame({"date": [D[0], D[5], D[9]], "symbol": ["A", "A", "B"], "momentum": [1.0, 3.0, 5.0]})
    e = exposures({"A": 0.2, "B": 0.6}, D[6], b, {"A": "Tech", "B": "Tech"}, features)
    assert e["beta"] == pytest.approx(1.0) and e["sector"]["Tech"] == pytest.approx(0.8)
    assert e["features"]["momentum"] == pytest.approx(3.0)  # B chỉ có số liệu sau asof
    assert e["coverage"]["momentum"] == pytest.approx(0.2)


def test_limits():
    sectors = {s: "Tech" for s in "ABCD"}
    beta = pd.Series(2.0, index=list("ABCD"))
    names = {v.limit for v in check_limits({s: 0.2 for s in "ABCD"}, "stocks", LIMITS, sectors, beta)}
    assert names == {"max_weight", "max_sector_weight", "beta_max"}
    assert [v.limit for v in check_limits({"A": 0.1}, "stocks", LIMITS, sectors, beta)] == ["beta_min"]
    assert {v.limit for v in check_limits({"A": 0.1}, "stocks", LIMITS)} == {"max_sector_weight", "beta_unknown"}
    assert not check_limits({}, "stocks", LIMITS, sectors, beta)
    bad = check_limits({"A": 0.9, "B": 0.3, "C": -0.1}, "crypto_spot", LIMITS, vol_annual=0.9)
    assert {v.limit for v in bad} == {"long_only", "leverage", "max_weight", "target_vol"}


def test_var_cvar_hand():
    returns = [-0.01 * i for i in range(1, 11)] + [0.05] * 10
    var, cvar = var_cvar(returns, 0.90)
    assert var == pytest.approx(0.081)  # nội suy giữa lỗ thứ 18 (0.08) và 19 (0.09)
    assert cvar == pytest.approx((0.09 + 0.10) / 2)


def test_stress_periods_shock_and_coverage():
    days = pd.date_range("2020-01-01", "2020-01-10")
    a = pd.DataFrame({"date": days, "symbol": "A", "adj_close": [100, 100, 80, 60, 70, 80, 90, 90, 90, 90]})
    b = pd.DataFrame({"date": days[5:], "symbol": "B", "adj_close": 10.0})
    periods = {"p": ["2020-01-02", "2020-01-07"], "future": ["2020-01-08", "2020-02-01"]}
    out = period_stress({"A": 0.5, "B": 0.25}, pd.concat([a, b]), periods, days[-1]).set_index("period")
    assert out.loc["p", "return"] == pytest.approx(-0.05)
    assert out.loc["p", "max_drawdown"] == pytest.approx(0.2)
    assert (out.loc["p", "uncovered_weight"], out.loc["p", "uncovered"]) == (0.25, "B")
    assert np.isnan(out.loc["future", "return"]) and out.loc["future", "uncovered_weight"] == 0.75
    assert shock({"A": 0.5, "B": 0.25}, -0.2) == pytest.approx(-0.15)
    series, uncovered = portfolio_returns({"A": 0.5, "Z": 0.5}, daily_returns(a), days[-1], 5)
    assert len(series) == 5 and uncovered == pytest.approx(0.5)
