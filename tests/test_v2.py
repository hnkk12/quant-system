"""DỮ LIỆU GIẢ. V2: tín hiệu cài sẵn phải được tìm ra, nhiễu thuần thì không."""
import numpy as np
import pandas as pd
import pytest

from alpha import ml, ml_v2
from data.config import load_config
from portfolio import har, tilt
from tests.sample import _prices

GRID = [("ridge", {"alpha": 10.0}), ("lgbm", {"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 20})]
SYMBOLS = [f"FAKE{i:02d}" for i in range(40)]
NEW = ["sue_eps", "ann_ret"]
COLUMNS = ml.FEATURES + NEW


def cfg():
    return {**load_config("strategy")["ml"], "min_train_years": 2}


def make(strength, seed=5):
    """Lợi suất tháng sau của mỗi mã cộng `strength` * sue_eps biết tại cuối tháng này."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-01", "2020-12-31")
    month = days.to_period("M")
    months = month.unique()
    signal = rng.normal(size=(len(months), len(SYMBOLS)))
    drift = np.vstack([np.zeros(len(SYMBOLS)), signal[:-1]]) * strength
    codes = months.get_indexer(month)
    returns = drift[codes] / 21 + rng.normal(0, 0.02, (len(days), len(SYMBOLS)))
    close = 100 * np.exp(np.cumsum(returns, axis=0))
    prices = pd.DataFrame(close, index=days, columns=SYMBOLS).stack().rename("adj_close")
    prices = prices.rename_axis(["date", "symbol"]).reset_index()
    ends = pd.Series(days, index=days).groupby(month).max()
    features = pd.MultiIndex.from_product([ends, SYMBOLS], names=["date", "symbol"]).to_frame(index=False)
    features["sector"] = np.where(features["symbol"] < "FAKE20", "Tech", "Health")
    features[COLUMNS] = rng.normal(size=(len(features), len(COLUMNS)))
    features["sue_eps"] = signal.ravel()
    return features, prices


def results(strength, horizons):
    features, prices = make(strength)
    return ml_v2.walk_forward(features, prices, cfg(), COLUMNS, horizons, grid=GRID)


@pytest.mark.parametrize("horizons", [(3,), (1, 3, 6)])
def test_planted_signal_found(horizons):
    out = results(0.06, horizons)
    for name, scores in out["scores"].items():
        mean, t, _ = ml_v2.ic_stats(ml_v2.monthly_ic(out["samples"], scores), horizons)
        assert mean > 0.05 and t > 2, (name, mean, t)
    ic = ml_v2.feature_ic(out["samples"], out["scores"]["ridge"]["signal_date"].unique(), NEW).set_index("dac_trung")
    assert ic.loc["sue_eps", "t"] > 2 and abs(ic.loc["ann_ret", "ic"]) < 0.05


@pytest.mark.parametrize("horizons", [(3,), (1, 3, 6)])
def test_pure_noise_not_found(horizons):
    """Gộp 6 bộ nhiễu: một bộ đơn lẻ có thể vượt t > 2 do may rủi (seed 5 từng cho t = 3,7)."""
    rows = {}
    for seed in (5, 100, 101, 102, 103, 104):
        features, prices = make(0.0, seed)
        out = ml_v2.walk_forward(features, prices, cfg(), COLUMNS, horizons, grid=GRID)
        for name, scores in out["scores"].items():
            rows.setdefault(name, []).append(ml_v2.ic_stats(ml_v2.monthly_ic(out["samples"], scores), horizons)[:2])
    for name, values in rows.items():
        mean, t = np.array(values).T
        assert abs(mean.mean()) < 0.03 and (t > 2).sum() <= 1, (name, mean, t)


def test_labels_and_purge():
    features, prices = make(0.0)
    samples = ml_v2.make_samples(features, prices, COLUMNS, (1, 3, 6))
    d = samples["date"].unique()
    assert (samples.loc[samples["date"] == d[0], "label_end"] == d[6]).all()
    assert samples.loc[samples["date"] >= d[-6], "label"].isna().all()
    assert ml_v2.gap_months(cfg(), (1, 3, 6)) == 6 and ml_v2.gap_months(cfg(), (3,)) == 3
    for _, test, train in ml.blocks(samples, 2, 6):
        first = samples.loc[test, "date"].min()
        assert samples.loc[train, "label_end"].max() <= first - pd.DateOffset(months=6) + pd.offsets.MonthEnd(0)


def test_no_lookahead():
    """Đổi giá và đặc trưng sau mốc không làm đổi điểm của các năm test trước mốc."""
    features, prices = make(0.06)
    cut = pd.Timestamp("2018-11-30")
    changed_p = prices.assign(adj_close=prices["adj_close"].where(prices["date"] <= cut, prices["adj_close"] * 3))
    changed_f = features.copy()
    changed_f.loc[changed_f["date"] > cut, COLUMNS] = 0.0
    a = ml_v2.walk_forward(features, prices, cfg(), COLUMNS, (1, 3, 6), grid=GRID)["scores"]["mean"]
    b = ml_v2.walk_forward(changed_f, changed_p, cfg(), COLUMNS, (1, 3, 6), grid=GRID)["scores"]["mean"]
    pd.testing.assert_frame_equal(a[a["signal_date"] <= cut], b[b["signal_date"] <= cut])


def test_har():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2010-01-01", "2020-12-31")
    sigma = np.where(days.year == 2018, 0.03, 0.005)
    bench = _prices(rng, ["^SP500TR"], days)
    bench["adj_close"] = 100 * np.exp(np.cumsum(rng.normal(0, 1, len(days)) * sigma))
    dates = pd.to_datetime(["2011-06-30", "2017-12-29", "2018-12-31"])
    w = har.weights(bench, dates).set_index("signal_date")["weight"]
    assert w.iloc[0] == 1.0 and w.iloc[1] == 1.0 and w.iloc[2] < 0.6  # thiếu lịch sử, yên, biến động cao
    cut = bench.assign(adj_close=bench["adj_close"].where(bench["date"] <= dates[1], 1.0))
    assert har.exposure(cut, dates[:2]).equals(har.exposure(bench, dates[:2]))
    base = pd.DataFrame({"signal_date": dates[1:2], "symbol": "A", "weight": 0.8})
    scaled = har.scale(base, pd.Series([0.5, 0.25], index=dates[1:]), dates)
    assert scaled["weight"].tolist() == [0.4, 0.2]


def test_tilt_limits():
    rng = np.random.default_rng(2)
    names = [f"S{i:03d}" for i in range(80)]
    sectors = {s: f"g{i % 4}" for i, s in enumerate(names)}
    load = rng.normal(0, 1, (80, 3))
    cov = pd.DataFrame(0.01 * load @ load.T + np.diag(np.full(80, 0.05)), index=names, columns=names)
    cap = pd.Series(rng.lognormal(0, 1, 80), index=names)
    base = cap / cap.sum()
    mu = pd.Series(rng.uniform(-0.5, 0.5, 80), index=names)
    w = tilt.tilt_once(base, mu, cov, sectors, base, turnover_penalty=0.0)
    a = (w - base).to_numpy()
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    assert np.abs(a).max() <= 0.02 + 1e-5
    assert np.sqrt(a @ cov.to_numpy() @ a) <= 0.03 + 1e-4
    assert pd.Series(a, index=names).groupby(sectors).sum().abs().max() <= 0.05 + 1e-4
    assert mu @ a > 0
