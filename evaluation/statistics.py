"""Block bootstrap, Deflated Sharpe (Bailey & López de Prado), PBO bằng CSCV; sổ ghi số lần thử."""
import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from data import io
from data.config import ROOT, data_dir

EULER = 0.5772156649015329
TRIAL_KEY = ["stage", "market", "name", "config"]


def _sharpe(x, axis=-1):
    std = x.std(axis=axis, ddof=1)
    return np.divide(x.mean(axis=axis), std, out=np.zeros_like(std), where=std > 0)


def bootstrap_sharpe(returns, periods, benchmark=None, block=21, n_boot=2000, seed=0, level=0.95):
    """Khoảng tin cậy Sharpe (năm) bằng block bootstrap vòng; có benchmark thì thêm chênh lệch lấy mẫu theo cặp."""
    data = pd.concat([returns] + ([benchmark] if benchmark is not None else []), axis=1, join="inner").dropna()
    x = data.to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (n_boot, int(np.ceil(n / block))))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    scale, tail = np.sqrt(periods), (1 - level) / 2
    sample = _sharpe(x[:, 0][index]) * scale
    out = {"sharpe": float(_sharpe(x[:, 0]) * scale), "low": float(np.quantile(sample, tail)),
           "high": float(np.quantile(sample, 1 - tail)), "n": n}
    if benchmark is not None:
        diff = sample - _sharpe(x[:, 1][index]) * scale
        out |= {"diff": float((_sharpe(x[:, 0]) - _sharpe(x[:, 1])) * scale),
                "diff_low": float(np.quantile(diff, tail)), "diff_high": float(np.quantile(diff, 1 - tail)),
                "p_diff_le_0": float((diff <= 0).mean())}
    return out


def deflated_sharpe(returns, trial_sharpes, periods, n_trials=None):
    """Xác suất Sharpe thật > 0 sau khi trừ hao số lần thử. trial_sharpes: Sharpe NĂM của các lần thử."""
    r = pd.Series(returns).dropna().to_numpy()
    trials = np.asarray(pd.Series(trial_sharpes).dropna(), dtype=float) / np.sqrt(periods)
    n_trials = n_trials or len(trials)
    sr0 = 0.0
    if n_trials > 1 and len(trials) > 1:
        sr0 = trials.std(ddof=1) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials)
                                    + EULER * norm.ppf(1 - 1 / (n_trials * np.e)))
    sr = float(_sharpe(r))
    denom = np.sqrt(max(1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr ** 2, 1e-12))
    return {"dsr": float(norm.cdf((sr - sr0) * np.sqrt(len(r) - 1) / denom)), "sr0": float(sr0 * np.sqrt(periods)),
            "n_trials": int(n_trials)}


def pbo(returns, splits=16):
    """returns: DataFrame [ngày, phương án]. Tỷ lệ tổ hợp mà phương án tốt nhất trong mẫu rơi nửa dưới ngoài mẫu."""
    x = pd.DataFrame(returns).dropna().to_numpy()
    n_trials = x.shape[1]
    if n_trials < 2 or len(x) < 2 * splits:
        return {"pbo": np.nan, "combinations": 0}
    blocks = np.array_split(x, splits)
    total = np.array([b.sum(axis=0) for b in blocks])
    square = np.array([(b ** 2).sum(axis=0) for b in blocks])
    count = np.array([len(b) for b in blocks], dtype=float)
    combos = list(itertools.combinations(range(splits), splits // 2))
    inside = np.zeros((len(combos), splits))
    inside[np.arange(len(combos))[:, None], np.array(combos)] = 1

    def sharpe(mask):
        n = (mask @ count)[:, None]
        mean = (mask @ total) / n
        var = np.maximum((mask @ square) / n - mean ** 2, 0)
        return np.divide(mean, np.sqrt(var), out=np.zeros_like(mean), where=var > 0)

    train, test = sharpe(inside), sharpe(1 - inside)
    best = train.argmax(axis=1)
    chosen = test[np.arange(len(combos)), best][:, None]
    rank = (test < chosen).sum(axis=1) + ((test == chosen).sum(axis=1) + 1) / 2
    relative = rank / (n_trials + 1)
    return {"pbo": float((relative <= 0.5).mean()), "combinations": len(combos)}


LEDGER = ROOT / "experiments.csv"
TRIAL_TABLES = {"stocks": ["stocks_prices", "stocks_benchmark", "fundamentals", "membership", "splits", "issuers"],
                "crypto": ["crypto_spot"]}


def real_data_dir():
    """data/ của checkout chính (worktree dùng chung thư mục này)."""
    git = ROOT / ".git"
    main = ROOT
    if git.is_file():
        main = Path(git.read_text(encoding="utf-8").split("gitdir:", 1)[1].strip()).parents[2]
    return main / "data"


def data_hash(market):
    """Hash các bảng mà một nhóm lần thử dùng; thiếu bảng nào thì bỏ bảng đó."""
    names = TRIAL_TABLES.get(market) or [t for tables in TRIAL_TABLES.values() for t in tables]
    h, found = hashlib.sha1(), False
    for name in names:
        path = io.table_path(name)
        if path.exists():
            h.update(path.read_bytes())
            found = True
    return h.hexdigest()[:10] if found else ""


def log_trials(path, rows):
    """rows: dict có stage, market, name, config, sharpe, cagr, max_drawdown.

    Khóa gồm cả hash dữ liệu: chạy lại trên dữ liệu khác thì giữ số cũ và thêm dòng ghi chú "chạy lại".
    Trả về mỗi lần thử (stage, market, name, config) một dòng mới nhất, dùng để đếm số lần thử.
    Sổ thật (experiments.csv) chỉ được ghi khi QF_DATA_DIR là thư mục dữ liệu thật.
    """
    path = Path(path)
    hashes = {m: data_hash(m) for m in {r["market"] for r in rows}}
    new = pd.DataFrame(rows)
    new["data"] = new["market"].map(hashes)
    new["note"] = ""
    if path.exists():
        old = pd.read_csv(path, dtype={"config": str, "data": str, "note": str})
        for column in ("data", "note"):
            old[column] = old[column].fillna("") if column in old else ""
        seen = {}
        for key, d in zip(old[TRIAL_KEY].itertuples(index=False, name=None), old["data"]):
            seen.setdefault(key, set()).add(d)
        new["note"] = ["chạy lại (dữ liệu đổi), không tính thêm lần thử" if seen.get(k, set()) - {d} else ""
                       for k, d in zip(new[TRIAL_KEY].itertuples(index=False, name=None), new["data"])]
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(TRIAL_KEY + ["data"], keep="last")
    if path.resolve() == LEDGER.resolve() and data_dir().resolve() != real_data_dir().resolve():
        print(f"Không ghi {path.name}: QF_DATA_DIR không phải thư mục dữ liệu thật ({real_data_dir()}).",
              file=sys.stderr)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(path, index=False, float_format="%.6f")
    return new.drop_duplicates(TRIAL_KEY, keep="last").reset_index(drop=True)
