"""Vòng M: TÌM (2013-2017) cho năm cách gộp, khóa một bản, mở KIỂM (2018 tới trước holdout) đúng một lần.

python -m systematic.study tim | khoa | kiem
"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from evaluation.methods import newey

from . import base, combine, risk_model, simulate

SPLIT = pd.Timestamp("2018-01-01")
START = pd.Timestamp("2013-01-01")
LOCK, OPENED = base.OUT / "KHOA.json", base.OUT / "DA_MO_KIEM.txt"


def study_weeks(model, window):
    """Tuần của từng đoạn; bỏ tuần cuối để lãi không tràn sang đoạn sau."""
    d = model.weeks
    k = (d >= START) & (d < SPLIT) if window == "tìm" else d >= SPLIT
    return list(np.flatnonzero(k)[:-1])


def load():
    d = base.load()
    model = risk_model.cached(d, base.fundamentals(d))
    keys, z, fwd = combine.panel(d, None, model)
    return d, model, keys, z, fwd


def one(method, window):
    d, model, keys, z, fwd = load()
    weeks = study_weeks(model, window)
    s = combine.streams(z, fwd)
    w = combine.weights(s, np.array([k[0] for k in keys]), method, int(model.weeks.searchsorted(START)))
    score = combine.scores(z, w)
    value = combine.ic(score, fwd, model.e.member)[weeks]
    targets = simulate.core_targets(d, model.e, simulate.issuers())
    core, held = simulate.core_path(d, model.e, weeks, targets)
    ls, ls_book, a = simulate.long_short(d, model, score, weeks)
    lo, lo_book, b = simulate.long_only(d, model, score, weeks, held)
    predicted = np.array([model.volatility(ls_book[k], k) for k in weeks])
    active = np.array([model.volatility(lo_book[k] - held[k], k) for k in weeks])
    info = {"method": method, "window": window, "ic": float(np.nanmean(value)), "ic_t": float(newey(value, 4)[1]),
            "ls_failed": sum(v == "failed" for v in a.values()), "lo_failed": sum(v == "failed" for v in b.values()),
            "ls_vol_forecast": float(predicted.mean()), "lo_te_forecast": float(active.mean()),
            "ls_names": float(np.mean([(np.abs(ls_book[k]) > 0).sum() for k in weeks])),
            "lo_names": float(np.mean([(lo_book[k] > 0).sum() for k in weeks]))}
    return info, w, {"ls": ls, "lo": lo, "core": core}, ls_book, lo_book


def table(results):
    rows = []
    for info, _, path, *_ in results:
        ls, ls2 = simulate.summary(path["ls"]), simulate.summary(path["ls"], extra_cost=1)
        lo, core = simulate.summary(path["lo"]), simulate.summary(path["core"])
        diff = path["lo"]["ret"] - path["core"]["ret"]
        twice = diff - (path["lo"]["fee"] - path["core"]["fee"])
        ir = lambda x: float(x.mean() / x.std(ddof=1) * np.sqrt(252))
        gross = path["ls"]["ret"] + path["ls"]["fee"] + path["ls"]["borrow"]
        rows.append(info | {"ls_sharpe": ls["sharpe"], "ls_sharpe_gross": ir(gross), "ls_sharpe_2x": ls2["sharpe"], "ls_cagr": ls["cagr"],
                            "ls_vol": ls["vol"], "ls_dd": ls["max_drawdown"], "ls_turnover": ls["turnover_year"],
                            "ls_cost": ls["fee_year"], "ls_gross": ls["gross"], "lo_cagr": lo["cagr"], "core_cagr": core["cagr"],
                            "lo_sharpe": lo["sharpe"], "core_sharpe": core["sharpe"], "lo_ir": ir(diff), "lo_ir_2x": ir(twice),
                            "lo_te": float(diff.std(ddof=1) * np.sqrt(252)), "lo_turnover": lo["turnover_year"],
                            "core_turnover": core["turnover_year"]})
    return pd.DataFrame(rows)


def search():
    results = Parallel(5)(delayed(one)(m, "tìm") for m in combine.METHODS)
    t = table(results)
    t.to_csv(base.OUT / "tim.csv", index=False, float_format="%.5f")
    pd.to_pickle(results, base.CACHE / "tim.pkl")
    print(t.set_index("method").drop(columns="window").T.round(3).to_string())


def lock():
    t = pd.read_csv(base.OUT / "tim.csv").set_index("method")
    if LOCK.exists():
        raise SystemExit("đã khóa")
    pick = t["ls_sharpe"].idxmax()
    LOCK.write_text(json.dumps({"method": pick, "rule": "Sharpe LS sau phí cao nhất ở TÌM",
                                "ls_sharpe_tim": t.loc[pick, "ls_sharpe"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(LOCK.read_text(encoding="utf-8"))


def check():
    if OPENED.exists():
        raise SystemExit(f"KIỂM đã mở: {OPENED.read_text(encoding='utf-8')}")
    method = json.loads(LOCK.read_text(encoding="utf-8"))["method"]
    OPENED.write_text(f"{method}\n", encoding="utf-8")
    result = one(method, "kiểm")
    pd.to_pickle(result, base.CACHE / "kiem.pkl")
    t = table([result])
    t.to_csv(base.OUT / "kiem.csv", index=False, float_format="%.5f")
    print(t.T.to_string())


if __name__ == "__main__":
    {"tim": search, "khoa": lock, "kiem": check}[sys.argv[1]]()
