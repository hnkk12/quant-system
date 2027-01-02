"""Công thức gốc (PLAN 6.1): 40% đà tăng 12-1 + 30% chất lượng (ROE, biên FCF) + 30% định giá E/P."""
import pandas as pd

from features.preprocess import process, zscore

COLUMNS = ["signal_date", "symbol", "score", "momentum", "quality", "value"]


def quality_score(g, limits=(0.01, 0.99)):
    """Một ngày, index = symbol. ROE không xác định khi vốn chủ âm: lấy trung bình các tỷ số còn có."""
    parts = [process(g[c].astype(float), g["sector"], g["log_market_cap"], limits) for c in ("roe", "fcf_margin")]
    return zscore(pd.concat(parts, axis=1).mean(axis=1).dropna()).reindex(g.index)


def score(features, weights, limits=(0.01, 0.99)):
    """features (chỉ mã trong vũ trụ): date, symbol, sector, mom_12_1, roe, fcf_margin, ep, log_market_cap.

    Trả (scores, log). Thiếu một thành phần thì loại mã ở kỳ đó.
    """
    rows, log = [], []
    for date, g in features.groupby("date"):
        g = g.set_index("symbol")

        def prep(column, mask=None):
            s = g[column].astype(float)
            if mask is not None:
                s = s.where(mask)
            return process(s, g["sector"], g["log_market_cap"], limits)

        momentum = prep("mom_12_1")
        quality = quality_score(g, limits)
        negative = g["ep"] < 0
        value = prep("ep", ~negative)
        value[negative] = value.min() if value.notna().any() else 0.0  # lợi nhuận âm: hạng thấp nhất
        parts = pd.DataFrame({"momentum": momentum, "quality": quality, "value": value}, index=g.index)
        full = parts.dropna()
        dropped = len(parts) - len(full)
        if dropped:
            missing = {c: int(parts[c].isna().sum()) for c in parts}
            log.append((date, f"loại {dropped}/{len(parts)} mã thiếu thành phần {missing}"))
        total = sum(full[c] * w for c, w in weights.items())
        rows.append(full.assign(score=total, signal_date=date).rename_axis("symbol").reset_index())
    scores = pd.concat(rows, ignore_index=True)[COLUMNS] if rows else pd.DataFrame(columns=COLUMNS)
    return scores, pd.DataFrame(log, columns=["signal_date", "message"])
