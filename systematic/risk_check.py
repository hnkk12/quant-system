"""Kiểm M1: tỷ số thiên lệch và QLIKE của mô hình nhân tố so với Ledoit-Wolf, trên lãi 5 phiên kế tiếp.

`python -m systematic.risk_check` ghi report/lab/m/rui_ro.csv, rui_ro_tuan.csv.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.covariance import LedoitWolf

from portfolio import core

from . import base, risk_model

N_RANDOM, H = 50, 5
FROM, SPLIT = pd.Timestamp("2013-01-01"), pd.Timestamp("2018-01-01")


def core_weights(d, w, cap, issuers):
    c = pd.Series(np.where(np.isfinite(cap), cap, np.nan), d.columns).dropna()
    return core.weights(core.one_per_company(c, issuers)).reindex(d.columns).fillna(0).to_numpy()


def min_variance(x, f, s, k):
    """Phương sai nhỏ nhất, tổng 1, không chặn bán khống: phép thử khó nhất cho mô hình rủi ro."""
    d = 1 / s[k] ** 2
    a = x[k]
    keep = np.linalg.eigvalsh(f).min() > 0
    f = f if keep else f + np.eye(len(f)) * 1e-10
    inner = np.linalg.inv(np.linalg.inv(f) + (a * d[:, None]).T @ a)
    solve = lambda v: d * v - d * (a @ (inner @ (a.T @ (d * v))))
    h = solve(np.ones(k.sum()))
    return h / h.sum()


def _week(w, x, f, s, member, past, future, core50):
    k = member & np.isfinite(s) & (np.isfinite(past).sum(0) >= 200)
    names = np.flatnonzero(k)
    rng = np.random.default_rng(w)
    r = np.where(np.isfinite(past[:, k]), past[:, k], np.nanmean(past[:, k], axis=1, keepdims=True))
    lw = LedoitWolf().fit(r).covariance_
    sets = [("50 công ty lớn", core50[k] / core50[k].sum())]
    for _ in range(N_RANDOM):
        h = np.zeros(len(names))
        h[rng.choice(len(names), 50, replace=False)] = 1 / 50
        sets.append(("mua ngẫu nhiên", h))
        h = np.zeros(len(names))
        pick = rng.choice(len(names), 100, replace=False)
        h[pick[:50]], h[pick[50:]] = 1 / 50, -1 / 50
        sets.append(("mua/bán khống ngẫu nhiên", h))
    ret = np.nan_to_num(future[:, k])
    out = []
    a, sk = x[k], s[k]
    ours = min_variance(x, f, s, k)
    theirs = np.linalg.solve(lw, np.ones(len(names)))
    theirs /= theirs.sum()
    for name, h, only in [*[(n, h, None) for n, h in sets], ("phương sai nhỏ nhất", ours, "nhân tố"),
                          ("phương sai nhỏ nhất", theirs, "Ledoit-Wolf")]:
        real = float((ret @ h).sum())
        b = h @ a
        for model, var in (("nhân tố", b @ f @ b + (h ** 2 * sk ** 2).sum()), ("Ledoit-Wolf", h @ lw @ h)):
            if only in (None, model):
                out.append((w, name, model, float(var * len(ret)), real))
    return out


def run():
    d = base.load()
    m = risk_model.cached(d, base.fundamentals(d))
    issuers = base.m.table("issuers").drop_duplicates("symbol", keep="last").set_index("symbol")["cik"].to_dict()
    r = d.ret.to_numpy(np.float32)
    weeks = [w for w in range(m.first, len(m.weeks) - 1) if m.weeks[w] >= FROM]
    rows = Parallel(6)(delayed(_week)(w, *m.at(w), m.e.member[w], r[m.e.at[w] - 251:m.e.at[w] + 1],
                                      r[m.e.at[w] + 1:m.e.at[w + 1] + 1], core_weights(d, w, m.e.cap[w], issuers))
                       for w in weeks)
    t = pd.DataFrame([x for q in rows for x in q], columns=["week", "set", "model", "var", "ret"])
    t["date"] = m.weeks[t["week"]]
    t["window"] = np.where(t["date"] < SPLIT, "tìm", "kiểm")
    t["z2"] = t["ret"] ** 2 / t["var"]
    t["qlike"] = t["z2"] + np.log(t["var"])
    g = t.groupby(["window", "set", "model"])
    table = pd.DataFrame({"bias": np.sqrt(g["z2"].mean()), "qlike": g["qlike"].mean(),
                          "vol": np.sqrt(g["ret"].apply(lambda x: (x ** 2).mean()) * 52)}).reset_index()
    base.OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(base.OUT / "rui_ro.csv", index=False, float_format="%.4f")
    core50 = t[t["set"] == "50 công ty lớn"].pivot(index="date", columns="model", values="var")
    core50["ret"] = t[(t["set"] == "50 công ty lớn") & (t["model"] == "nhân tố")].set_index("date")["ret"]
    core50.to_csv(base.OUT / "rui_ro_tuan.csv", float_format="%.8f")
    print(table.round(3).to_string(index=False))
    q = table[table["window"] == "tìm"].groupby("model")[["bias", "qlike"]].mean()
    ok = abs(q.loc["nhân tố", "bias"] - 1) <= 0.2 and q.loc["nhân tố", "qlike"] <= q.loc["Ledoit-Wolf", "qlike"] + 0.02
    print(q.round(3).to_string(), "\nCỬA M1:", "ĐẠT" if ok else "TRƯỢT")
    return ok


if __name__ == "__main__":
    run()
