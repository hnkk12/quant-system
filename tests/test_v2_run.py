"""DỮ LIỆU GIẢ: chạy cả run_v2 từ đầu tới báo cáo."""
import numpy as np
import pandas as pd

from data.config import load_config
from data.schema import FUNDAMENTAL_FIELDS
from report import v2
from tests.sample import _prices

GRID = [("ridge", {"alpha": 10.0}), ("lgbm", {"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 20})]


def fake():
    rng = np.random.default_rng(0)
    symbols = [f"FAKE{i:02d}" for i in range(40)]
    days = pd.bdate_range("2013-01-01", "2021-12-31")
    fundamentals = pd.DataFrame([
        (s, q, q + pd.Timedelta(days=40), f, 1e8 if f == "shares_outstanding" else rng.uniform(5e8, 1e9))
        for s in symbols for q in pd.date_range("2013-01-01", "2021-12-31", freq="QE") for f in FUNDAMENTAL_FIELDS],
        columns=["symbol", "period_end", "filed", "field", "value"])
    ends = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    new = pd.MultiIndex.from_product([ends, symbols], names=["date", "symbol"]).to_frame(index=False)
    new["sue_eps"] = rng.normal(size=len(new))
    new["ann_ret"] = np.nan
    return {"prices": _prices(rng, symbols, days), "benchmark": _prices(rng, ["^SP500TR"], days),
            "fundamentals": fundamentals, "splits": pd.DataFrame(columns=["date", "symbol", "ratio"]),
            "membership": pd.DataFrame({"symbol": symbols, "start_date": days[0], "end_date": pd.NaT,
                                        "sector": [f"g{i % 5}" for i in range(40)]}),
            "issuers": {}, "features_new": new}


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("QF_WORKERS", "1")
    data = fake()
    factors = pd.DataFrame({"date": data["benchmark"]["date"], "rf": 0.00005})
    cfg = {**load_config("strategy")["ml"], "min_train_years": 2}
    out = v2.run_v2(data, factors, out_dir=tmp_path, experiments=tmp_path / "experiments.csv", grid=GRID, cfg=cfg)
    t = out["table"]
    assert set(t.index) == {"sp500", *v2.PLANS, *[p + v2.OLD_SUFFIX for p in v2.PLANS if p != "V5"]}
    assert t.loc[list(v2.PLANS), "sharpe"].notna().all() and out["path"].exists()
    assert not t.loc["V2", "dat"] or t.loc["V2", "t_ic"] > 2
    ledger = pd.read_csv(tmp_path / "experiments.csv")
    assert (ledger["stage"] == "V2").all() and len(ledger) == out["n_trials"]
