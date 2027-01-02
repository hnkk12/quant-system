"""Kết luận vòng M: khoảng tin cậy, p một phía, Holm, phân rã lãi lỗ, và tín hiệu độc lập. Đọc kết quả đã lưu, không chạy lại KIỂM."""
import json

import numpy as np
import pandas as pd

from evaluation.statistics import bootstrap_sharpe

from . import attribution, base, combine, simulate, study


def boot(x, **k):
    b = bootstrap_sharpe(x, 252, block=21, n_boot=5000, **k)
    rng = np.random.default_rng(1)
    v = x.to_numpy() - x.mean()
    n, start = len(v), rng.integers(0, len(v), (5000, int(np.ceil(len(v) / 21))))
    i = ((start[:, :, None] + np.arange(21)) % n).reshape(5000, -1)[:, :n]
    s = v[i]
    null = s.mean(1) / s.std(1, ddof=1) * np.sqrt(252)
    return {"sharpe": b["sharpe"], "low": b["low"], "high": b["high"], "p": float((null >= b["sharpe"]).mean())}


def run():
    d, model, keys, z, fwd = study.load()
    tim = {r[0]["method"]: r for r in pd.read_pickle(base.CACHE / "tim.pkl")}
    kiem = pd.read_pickle(base.CACHE / "kiem.pkl")
    method = kiem[0]["method"]
    out, curves = {}, []
    for window, r in (("tìm", tim[method]), ("kiểm", kiem)):
        p = r[2]
        gap = p["lo"]["ret"] - p["core"]["ret"]
        out[window] = {"LS": boot(p["ls"]["ret"]), "LO": boot(gap)}
        c = pd.DataFrame({"ls": p["ls"]["ret"], "lo": p["lo"]["ret"], "core": p["core"]["ret"]})
        curves.append(c.assign(window=window))
    a, b = out["kiểm"]["LS"]["p"], out["kiểm"]["LO"]["p"]
    first, second = sorted((a, b))
    holm = {first: min(1, 2 * first), second: max(min(1, 2 * first), second)}
    out["holm"] = {"H1": holm[a], "H2": holm[b]}
    s = combine.streams(z, fwd)
    first = int(model.weeks.searchsorted(study.START))
    out["signals"] = combine.effective_number(s[first:])
    out["dat"] = {k: v < 0.05 for k, v in out["holm"].items()}
    pd.concat(curves).to_csv(base.OUT / "duong_lai.csv", float_format="%.7f")

    # phân rã: danh mục 50 công ty lớn so với cả rổ, và bản mua/bán khống
    e = model.e
    targets = simulate.core_targets(d, e, simulate.issuers())
    parts = []
    for window in ("tìm", "kiểm"):
        weeks = study.study_weeks(model, window)
        _, held = simulate.core_path(d, e, weeks, targets)
        whole = {w: np.where(e.member[w], np.nan_to_num(e.cap[w]), 0) for w in weeks}
        whole = {w: v / v.sum() for w, v in whole.items()}
        core = attribution.daily(d, model, held, weeks)
        active = attribution.daily(d, model, held, weeks, minus=whole)
        book = (tim[method] if window == "tìm" else kiem)[3]
        ls = attribution.daily(d, model, book, weeks)
        for name, x in (("50 công ty lớn", core), ("50 công ty lớn trừ cả rổ", active), ("mua/bán khống", ls)):
            parts.append(attribution.yearly(x).rename_axis("nguồn").reset_index().assign(danh_muc=name, window=window))
    parts = pd.concat(parts)
    parts.to_csv(base.OUT / "phan_ra.csv", index=False, float_format="%.5f")
    fam = np.array([k[0] for k in keys])
    rows = []
    for j, k in enumerate(keys):
        for window in ("tìm", "kiểm"):
            v = s[study.study_weeks(model, window), j]
            rows.append((k[0], k[1], window, np.nanmean(v) / np.nanstd(v) * np.sqrt(52)))
    t = pd.DataFrame(rows, columns=["family", "signal", "window", "sharpe"]).pivot(index=["family", "signal"], columns="window", values="sharpe")
    t.reset_index().to_csv(base.OUT / "tin_hieu.csv", index=False, float_format="%.4f")
    x = pd.DataFrame({f: np.nanmean(s[first:, fam == f], axis=1) for f in dict.fromkeys(fam)}).corr()
    x.to_csv(base.OUT / "tuong_quan_ho.csv", float_format="%.4f")
    out["ben"] = float(t["tìm"].corr(t["kiểm"], method="spearman"))
    (base.OUT / "KET_LUAN.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(parts.pivot_table(index="nguồn", columns=["danh_muc", "window"], values="mỗi năm", sort=False).round(4).to_string())
    print(parts.pivot_table(index="nguồn", columns=["danh_muc", "window"], values="phần rủi ro", sort=False).round(2).to_string())


if __name__ == "__main__":
    run()
