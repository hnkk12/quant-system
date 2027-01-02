"""Kiểm giới hạn của risk.yaml, trả danh sách vi phạm."""
from dataclasses import dataclass

import pandas as pd

from .exposures import sector_weights

TOL = 1e-6


@dataclass
class Violation:
    limit: str
    name: str      # mã, ngành hoặc "portfolio"
    value: float
    bound: float

    def __str__(self):
        return f"{self.limit} {self.name}: {self.value:.4f} (giới hạn {self.bound})"


def check_limits(weights, market, limits, sectors=None, beta=None, vol_annual=None, tol=TOL):
    """limits: config['limits']. Thiếu dữ liệu để kiểm cũng được báo (value = NaN)."""
    w = pd.Series(weights, dtype=float)
    w = w[w != 0]
    group = "stocks" if market == "stocks" else "crypto"
    lim = limits[group]
    out = [Violation("long_only", s, v, 0) for s, v in w[w < -tol].items()]
    if w.sum() > lim.get("max_leverage_spot", 1.0) + tol:
        out.append(Violation("leverage", "portfolio", w.sum(), lim.get("max_leverage_spot", 1.0)))
    out += [Violation("max_weight", s, v, lim["max_weight"]) for s, v in w[w > lim["max_weight"] + tol].items()]
    if group == "stocks":
        if sectors is None:
            out.append(Violation("max_sector_weight", "không có ngành", float("nan"), lim["max_sector_weight"]))
        else:
            sw = sector_weights(w, sectors)
            out += [Violation("max_sector_weight", s, v, lim["max_sector_weight"])
                    for s, v in sw[sw > lim["max_sector_weight"] + tol].items()]
        if w.empty:
            return out  # toàn tiền mặt: không xét beta
        missing = [s for s in w.index if beta is None or s not in beta.index]
        if missing:
            out.append(Violation("beta_unknown", ",".join(missing), float("nan"), float("nan")))
        else:
            total = float((w * beta[w.index]).sum())
            if total < lim["beta_min"] - tol:
                out.append(Violation("beta_min", "portfolio", total, lim["beta_min"]))
            if total > lim["beta_max"] + tol:
                out.append(Violation("beta_max", "portfolio", total, lim["beta_max"]))
    elif vol_annual is not None and vol_annual > lim["target_vol_annual"] + tol:
        out.append(Violation("target_vol", "portfolio", vol_annual, lim["target_vol_annual"]))
    return out
