"""Từ bảng điểm sang `weights` (HOP_DONG): chọn mã, ba cách chia tỷ trọng, giới hạn mục 7."""
import logging

import numpy as np
import pandas as pd

from data.config import load_config
from engine.types import CASH, WEIGHT_COLUMNS
from risk.covariance import covariance, daily_returns
from risk.exposures import betas
from risk.limits import check_limits

from .optimize import optimize_weights

METHODS = ("equal", "inverse_vol", "optimize")
LOG_COLUMNS = ["signal_date", "level", "message"]
logger = logging.getLogger(__name__)


def select(ranked, held, n, buffer_rank=None, sectors=None, max_per_sector=None):
    """ranked: mã theo điểm giảm dần. Mã đang giữ còn trong top `buffer_rank` được ưu tiên giữ.

    Ngành đã đủ `max_per_sector` mã thì bỏ qua, lấy mã xếp hạng kế tiếp.
    """
    keep = [s for s in ranked[:buffer_rank] if s in held] if buffer_rank else []
    chosen, count = [], {}
    for s in keep + [s for s in ranked if s not in keep]:
        if len(chosen) == n:
            break
        g = sectors.get(s, "Unknown") if sectors is not None else None
        if max_per_sector is not None and count.get(g, 0) >= max_per_sector:
            continue
        chosen.append(s)
        count[g] = count.get(g, 0) + 1
    return chosen


def cap_weights(raw, total, max_weight, sectors=None, max_sector=None):
    """Chia `total` theo tỷ lệ `raw` với trần mỗi mã và mỗi ngành; phần không chia được là tiền mặt."""
    raw = pd.Series(raw, dtype=float)
    w = pd.Series(0.0, index=raw.index)
    group = pd.Series([sectors.get(s, "Unknown") if sectors is not None else s for s in raw.index], index=raw.index)
    max_sector = max_sector if sectors is not None else np.inf
    free = raw.index
    for _ in range(2 * len(raw) + 1):
        rest = total - w.sum()
        if rest <= 1e-12 or len(free) == 0:
            break
        w[free] += rest * raw[free] / raw[free].sum()
        w = w.clip(upper=max_weight)
        sums = w.groupby(group).sum()
        for g in sums[sums > max_sector].index:
            w[group == g] *= max_sector / sums[g]
        sums = w.groupby(group).sum()
        free = w.index[(w < max_weight - 1e-12) & (group.map(sums) < max_sector - 1e-12)]
    return w


class _Period:
    """Một ngày tín hiệu: chọn mã và chia tỷ trọng. Chỉ nhận dữ liệu tới ngày đó."""

    def __init__(self, date, ranked, held, market, cfg, returns, bench, sectors, note):
        self.date, self.ranked, self.held, self.note = date, ranked, held, note
        self.stocks = market == "stocks"
        strategy, risk = cfg["strategy"], cfg["risk"]
        self.opt = strategy["portfolio"]["optimize"]
        self.limits = risk["limits"]
        self.lim = self.limits["stocks" if self.stocks else "crypto"]
        own = strategy["stocks" if self.stocks else "crypto"]
        self.n, self.buffer = own["n_holdings"], own.get("buffer_rank")
        self.sectors = sectors if self.stocks else None
        self.per_sector = int(self.lim["max_sector_weight"] * self.n + 1e-9) if self.stocks else None
        kind = "stocks" if self.stocks else "crypto"
        window = risk["covariance"]["window_days"][kind]
        min_obs = int(window * risk["covariance"]["min_obs_fraction"])
        self.year = 252 if self.stocks else 365
        pool = sorted(set(ranked))
        self._cov_args = (returns, date, window, min_obs)
        self._cache = {}
        self.beta = pd.Series(dtype=float)
        if self.stocks:
            self.beta = betas(returns, bench, date, pool, window, min_obs)
            missing = [s for s in pool if s not in self.beta.index]
            if missing:
                note("info", f"thiếu lịch sử, coi beta = 1: {','.join(missing[:10])} ({len(missing)} mã)")
                self.beta = pd.concat([self.beta, pd.Series(1.0, index=missing)])

    def choose(self):
        return select(self.ranked, self.held, self.n, self.buffer, self.sectors, self.per_sector)

    def cov(self, names):
        """Hiệp phương sai năm của đúng nhóm mã này (chỉ các mã đủ lịch sử)."""
        key = tuple(sorted(names))
        if key not in self._cache:
            returns, date, window, min_obs = self._cov_args
            self._cache[key] = covariance(returns, date, key, window, min_obs) * self.year
        return self._cache[key]

    def volatility(self, names):
        cov = self.cov(names)
        diag = pd.Series(np.sqrt(np.diag(cov)), index=cov.index, dtype=float)
        vol = diag.reindex(names)
        if vol.isna().any():
            self.note("info", f"thiếu biến động, dùng trung vị: {','.join(vol.index[vol.isna()])}")
            vol = vol.fillna(diag.median() if len(diag) else 1.0)
        return vol.where(vol > 0, 1.0)

    def full_cov(self, names):
        """Ma trận đủ cho mọi mã: mã thiếu lịch sử nhận phương sai trung vị, tương quan 0."""
        cov = self.cov(names)
        out = cov.reindex(index=names, columns=names)
        fill = self.volatility(names) ** 2
        out = out.fillna(0.0)
        for s in names:
            if s not in cov.index:
                out.loc[s, s] = fill[s]
        return out

    def heuristic(self, names, inverse_vol):
        total = len(names) / self.n
        raw = 1 / self.volatility(names) if inverse_vol else pd.Series(1.0, index=names)
        return cap_weights(raw, total, self.lim["max_weight"], self.sectors, self.lim.get("max_sector_weight"))

    def fix_beta(self, names, inverse_vol):
        """Đổi mã để beta vào khoảng; vẫn cao thì giảm tỷ trọng (giữ tiền mặt). Thấp quá thì để check_limits báo."""
        low, high = self.lim["beta_min"], self.lim["beta_max"]
        names = list(names)
        w = self.heuristic(names, inverse_vol)
        for _ in range(len(names)):
            total = float((w * self.beta[w.index]).sum())
            if low <= total <= high:
                break
            sign = 1 if total < low else -1
            worst = min(names, key=lambda s: sign * self.beta[s])
            rest = [s for s in names if s != worst]
            count = pd.Series([self.sectors.get(s, "Unknown") for s in rest], dtype=object).value_counts()
            candidate = next((s for s in self.ranked if s not in names
                              and sign * (self.beta[s] - self.beta[worst]) > 0
                              and count.get(self.sectors.get(s, "Unknown"), 0) < self.per_sector), None)
            if candidate is None:
                break
            self.note("info", f"chỉnh beta {total:.3f}: thay {worst} bằng {candidate}")
            names = rest + [candidate]
            w = self.heuristic(names, inverse_vol)
        total = float((w * self.beta[w.index]).sum())
        if total > high:
            self.note("warning", f"beta {total:.3f} > {high}: giảm tỷ trọng, giữ tiền mặt")
            w *= high / total
        return w

    def optimized(self, names, prev):
        ranks = pd.Series(np.arange(len(self.ranked), 0, -1) / len(self.ranked), index=self.ranked)
        total = min(len(names) / self.n, len(names) * self.lim["max_weight"])
        kwargs = dict(max_weight=self.lim["max_weight"], total=total, exact_total=self.stocks,
                      risk_aversion=self.opt["risk_aversion"], turnover_penalty=self.opt["turnover_penalty"])
        if self.stocks:
            kwargs.update(sectors=self.sectors, max_sector=self.lim["max_sector_weight"], beta=self.beta,
                          beta_range=(self.lim["beta_min"], self.lim["beta_max"]))
        else:
            kwargs.update(max_vol=self.lim["target_vol_annual"])
        return optimize_weights(ranks[names], self.full_cov(names), prev, **kwargs)

    def weights(self, method, prev):
        names = self.choose()
        if not names:
            return pd.Series(dtype=float)
        w = None
        if method == "optimize":
            w = self.optimized(names, prev)
            if w is None:
                self.note("warning", "tối ưu không khả thi: dùng dự phòng nghịch đảo biến động")
                method = "inverse_vol"
        if w is None:
            inverse = method == "inverse_vol"
            w = self.fix_beta(names, inverse) if self.stocks else self.heuristic(names, inverse)
        if not self.stocks:
            x = w.to_numpy()
            vol = float(np.sqrt(x @ self.full_cov(list(w.index)).to_numpy() @ x))
            if vol > self.lim["target_vol_annual"]:
                w *= self.lim["target_vol_annual"] / vol
        if w.sum() > 1:
            w /= w.sum()
        return w[w > 0]


def build_weights(scores, prices, market, method, sectors=None, benchmark=None, holdings=(), signal_dates=None,
                  config=None):
    """scores: `signal_date, symbol, score` (chỉ mã đủ điều kiện; crypto: đã lọc xu hướng).

    prices: bảng PRICE; sectors: {mã: ngành} và benchmark: bảng PRICE của mốc (bắt buộc với stocks).
    holdings: mã đang giữ trước ngày tín hiệu đầu tiên (tập mã, hoặc {mã: tỷ trọng}). signal_dates: thêm ngày không có mã nào (toàn tiền mặt).
    Trả (weights, log). Kỳ sau coi danh mục đích kỳ trước là đang giữ.
    """
    if method not in METHODS:
        raise ValueError(f"method phải thuộc {METHODS}")
    if market not in ("stocks", "crypto_spot"):
        raise ValueError("market: stocks | crypto_spot")
    if market == "stocks" and (sectors is None or benchmark is None):
        raise ValueError("stocks cần sectors và benchmark để áp giới hạn ngành, beta")
    cfg = config or {"strategy": load_config("strategy"), "risk": load_config("risk")}
    scores = scores.dropna(subset=["score"])
    if scores.duplicated(["signal_date", "symbol"]).any():
        raise ValueError("scores trùng (signal_date, symbol)")
    ranked = {pd.Timestamp(d): g.sort_values(["score", "symbol"], ascending=[False, True])["symbol"].tolist()
              for d, g in scores.groupby("signal_date")}
    dates = sorted(set(ranked) | {pd.Timestamp(d) for d in (signal_dates if signal_dates is not None else [])})
    returns = daily_returns(prices[prices["symbol"].isin(scores["symbol"].unique())])
    bench = None if benchmark is None else benchmark.set_index("date")["adj_close"].sort_index().pct_change()

    prev = pd.Series(dict(holdings) if isinstance(holdings, (dict, pd.Series)) else {}, dtype=float)
    held = set(prev.index) if isinstance(holdings, (dict, pd.Series)) else set(holdings)
    rows, log = [], []
    for date in dates:
        def note(level, message, date=date):
            log.append((date, level, message))
            logger.log(logging.WARNING if level != "info" else logging.INFO, "%s %s", date.date(), message)

        names = ranked.get(date, [])
        w = pd.Series(dtype=float)
        if names:
            period = _Period(date, names, held, market, cfg, returns, bench, sectors, note)
            w = period.weights(method, prev)
            x = w.to_numpy()
            vol = None if period.stocks else float(np.sqrt(x @ period.full_cov(list(w.index)).to_numpy() @ x))
            for v in check_limits(w, market, period.limits, sectors, period.beta, vol, tol=1e-5):
                note("violation", str(v))
        rows += [(date, s, float(v)) for s, v in w.sort_index().items()] or [(date, CASH, 0.0)]
        prev, held = w, set(w.index)
    weights = pd.DataFrame(rows, columns=WEIGHT_COLUMNS)
    weights["signal_date"] = pd.to_datetime(weights["signal_date"]).astype("datetime64[ns]")
    weights["symbol"], weights["weight"] = weights["symbol"].astype("str"), weights["weight"].astype(float)
    return weights, pd.DataFrame(log, columns=LOG_COLUMNS)
