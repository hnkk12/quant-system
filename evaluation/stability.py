"""Ba cửa thời gian và bộ chấm "ổn định" (docs/nghien_cuu/CHUONG_TRINH_QUY.md).

Cửa 1 tìm tòi (Q1), cửa 2 kiểm (Q2), cửa 3 xác nhận (Q3). Code tự chặn: cửa 2, 3 chỉ chạy một lần cho mỗi bản,
chỉ khi bản khóa tham số đã được duyệt; không cửa nào nhận ngày từ 24/12/2024.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.config import ROOT, load_config
from evaluation.statistics import TRIAL_KEY, bootstrap_sharpe, deflated_sharpe, pbo

GATES = {
    "Q1": {"default": (None, "2014-12-31"), "crypto": (None, "2021-12-31"), "events": ("2007-01-01", "2015-12-31")},
    "Q2": {"default": ("2015-01-01", "2019-12-31"), "crypto": ("2022-01-01", "2024-12-23"),
           "events": ("2016-01-01", "2019-12-31")},
    "Q3": {"default": ("2020-01-01", "2024-12-23"), "events": ("2020-01-01", "2024-12-23")},  # crypto không có cửa 3
}
LOCK_FILES = {"Q2": "KHOA_CUA2.md", "Q3": "KHOA_CUA3.md"}
APPROVED = "DUYỆT:"
ROLLING_YEARS = 3
ROLLING_SHARE = 0.65
NEIGHBOR_SHARE = 0.75
MAX_PBO = 0.3
MIN_DSR = 0.95  # giả định: đề bài không đặt ngưỡng, ghi trong bản khóa để duyệt


class GateError(RuntimeError):
    pass


def lock_dir():
    main = ROOT.parents[1] if ROOT.parent.name == ".wt" else ROOT
    return main / "docs" / "nghien_cuu"


def window(gate, market="default"):
    """(ngày đầu, ngày cuối) của cửa."""
    spans = GATES[gate]
    if market == "crypto" and "crypto" not in spans:
        raise GateError(f"crypto không có cửa {gate}")
    start, end = spans.get(market, spans["default"])
    end = pd.Timestamp(end)
    if end >= pd.Timestamp(load_config("data")["holdout"]["start"]):
        raise GateError("cửa chạm đoạn holdout")
    return (None if start is None else pd.Timestamp(start)), end


def check_dates(dates, gate, market="default"):
    """Từ chối mọi dữ liệu vượt ngày cuối của cửa (trong đó có đoạn holdout)."""
    _, end = window(gate, market)
    last = pd.Timestamp(max(dates))
    if last > end:
        raise GateError(f"dữ liệu tới {last:%d/%m/%Y}, cửa {gate} chỉ tới {end:%d/%m/%Y}")


def clip(table, gate, market="default", column=None):
    """Cắt bảng (cột `column` hoặc index) tới ngày cuối của cửa; giữ lịch sử trước đó để tính tín hiệu."""
    _, end = window(gate, market)
    key = table.index if column is None else table[column]
    return table[key <= end]


def params_hash(params):
    return hashlib.sha1(json.dumps(params, sort_keys=True, default=list).encode()).hexdigest()[:10]


def check_lock(gate, name, params, ledger, locks=None, filename=None):
    """Cửa 2, 3: bản phải có hash trong file khóa đã duyệt và chưa từng chạy cửa đó."""
    if gate == "Q1":
        return
    path = Path(locks or lock_dir()) / (filename or LOCK_FILES[gate])
    if not path.exists():
        raise GateError(f"chưa có {path.name}: ghi bản khóa tham số và chờ duyệt")
    text = path.read_text(encoding="utf-8")
    if not any(line.strip().startswith(APPROVED) for line in text.splitlines()):
        raise GateError(f"{path.name} chưa có dòng '{APPROVED}'")
    if params_hash(params) not in text:
        raise GateError(f"{name} (hash {params_hash(params)}) không có trong {path.name}: tham số khác bản khóa")
    ledger = Path(ledger)
    if ledger.exists():
        old = pd.read_csv(ledger, dtype=str)
        if ((old["stage"] == gate) & (old["name"] == name)).any():
            raise GateError(f"{name} đã chạy cửa {gate}: mỗi bản chỉ chạy một lần")


def record(ledger, gate, market, rows, data=""):
    """rows: name, config, sharpe, cagr, max_drawdown. Ghi nối vào sổ lần thử."""
    ledger = Path(ledger)
    new = pd.DataFrame(rows).assign(stage=gate, market=market, data=data, note="")
    columns = [*TRIAL_KEY, "sharpe", "cagr", "max_drawdown", "data", "note"]
    if ledger.exists():
        new = pd.concat([pd.read_csv(ledger, dtype={"config": str, "data": str, "note": str}), new[columns]],
                        ignore_index=True)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    new[columns].to_csv(ledger, index=False, float_format="%.6f")


def verdict(s):
    if s["stable"]:
        return "ổn định"
    return "qua kiểm, chưa đạt ổn định" if all(s[f"m{i}"] for i in range(1, 5)) else "trượt"


# ---------- chỉ số ----------

def excess(equity, rf):
    """rf: Series lãi mỗi phiên (cùng tần suất với equity)."""
    r = equity.pct_change().dropna()
    return r - rf.reindex(r.index).fillna(0) if rf is not None else r


def sharpe(r, periods):
    std = r.std()
    return float(r.mean() / std * np.sqrt(periods)) if std > 0 else np.nan


def max_drawdown(equity):
    return float(-(equity / equity.cummax() - 1).min())


def cagr(equity):
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if years > 0 else np.nan


def cagr_at_vol(equity, bench, rf, periods, spread=0.01):
    """Lãi/năm khi đưa về cùng biến động với mốc: vay (hoặc gửi) phần chênh, lãi vay = rf + `spread`/năm."""
    r, b = equity.pct_change().dropna(), bench.pct_change().dropna()
    k = float(b.std() / r.std())
    cash = rf.reindex(r.index).fillna(0) if rf is not None else 0.0
    scaled = k * r - (k - 1) * cash - max(k - 1, 0) * spread / periods
    return cagr(pd.concat([equity.iloc[:1] * 0 + 1, (1 + scaled).cumprod()]))


def beats(r, bench, periods):
    both = pd.concat([r, bench], axis=1, join="inner").dropna()
    return sharpe(both.iloc[:, 0], periods) > sharpe(both.iloc[:, 1], periods)


def rolling_share(r, bench, periods, years=ROLLING_YEARS):
    """Tỷ lệ cửa sổ `years` năm (trượt từng tháng) có Sharpe hơn mốc; NaN nếu đoạn ngắn hơn một cửa sổ."""
    both = pd.concat([r, bench], axis=1, join="inner").dropna()
    wins = []
    for start in pd.date_range(both.index[0], both.index[-1], freq="MS"):
        end = start + pd.DateOffset(years=years)
        if end > both.index[-1] + pd.Timedelta(days=7):
            break
        part = both[(both.index >= start) & (both.index < end)]
        wins.append(sharpe(part.iloc[:, 0], periods) > sharpe(part.iloc[:, 1], periods))
    return float(np.mean(wins)) if wins else np.nan


def without_best_year(r, bench, periods):
    """Bỏ năm mà phương án hơn mốc nhiều nhất; phần còn lại có còn hơn mốc không."""
    both = pd.concat([r, bench], axis=1, join="inner").dropna()
    total = np.log1p(both).groupby(both.index.year).sum()
    best = (total.iloc[:, 0] - total.iloc[:, 1]).idxmax()
    rest = both[both.index.year != best]
    return beats(rest.iloc[:, 0], rest.iloc[:, 1], periods) if len(rest) > 20 else False


def criteria(curves, bench, rf, periods, neighbors=(), drops=(), trial_sharpes=(), family=None):
    """Sáu mục "ổn định" trên một đoạn.

    curves: {base, cost2x, delay5: đường vốn}; bench: {base, cost2x, delay5} của mốc; neighbors, drops: đường vốn
    chi phí gốc của bản lân cận và bản bỏ từng tài sản; family: DataFrame lợi suất các bản cùng họ (cho PBO).
    """
    r, b = excess(curves["base"], rf), excess(bench["base"], rf)
    out = {"sharpe": sharpe(r, periods), "bench_sharpe": sharpe(b, periods), "cagr": cagr(curves["base"]),
           "max_drawdown": max_drawdown(curves["base"]), "bench_drawdown": max_drawdown(bench["base"])}
    out["m1"] = beats(r, b, periods) and out["max_drawdown"] <= out["bench_drawdown"] + 1e-12
    out["rolling"] = rolling_share(r, b, periods)
    out["m2"] = bool(out["rolling"] >= ROLLING_SHARE)
    out["cost2x_ok"] = beats(excess(curves["cost2x"], rf), excess(bench["cost2x"], rf), periods)
    out["delay_ok"] = beats(excess(curves["delay5"], rf), excess(bench["delay5"], rf), periods)
    out["neighbor_share"] = float(np.mean([beats(excess(e, rf), b, periods) for e in neighbors])) \
        if len(neighbors) else np.nan
    out["m3"] = bool(out["cost2x_ok"] and out["delay_ok"] and out["neighbor_share"] >= NEIGHBOR_SHARE)
    out["drop_ok"] = all(beats(excess(e, rf), b, periods) for e in drops)
    out["year_ok"] = without_best_year(r, b, periods)
    out["m4"] = bool(out["drop_ok"] and out["year_ok"])
    out["dsr"] = deflated_sharpe(r, trial_sharpes, periods)["dsr"] if len(trial_sharpes) else np.nan
    out["pbo"] = pbo(family)["pbo"] if family is not None else np.nan
    out["m5"] = bool(out["dsr"] >= MIN_DSR and out["pbo"] < MAX_PBO)
    boot = bootstrap_sharpe(r, periods, b, block=21 if periods == 252 else 30)
    out |= {"diff": boot["diff"], "diff_low": boot["diff_low"], "diff_high": boot["diff_high"],
            "uncertain": bool(boot["diff_low"] <= 0)}
    out["stable"] = all(out[f"m{i}"] for i in range(1, 6))
    return out
