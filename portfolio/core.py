"""Danh mục toàn cổ phiếu (N7, DECISIONS D42): 50 công ty lớn nhất theo vốn hóa, trần mỗi mã; tùy chọn trộn mã qua bộ lọc."""
import pandas as pd

from .allocate import cap

SIZE, LIMIT = 50, 0.10


def one_per_company(caps, issuers):
    """Công ty có nhiều hạng cổ phiếu (GOOG, GOOGL): giữ mã vốn hóa lớn nhất."""
    t = pd.DataFrame({"cap": caps, "who": [issuers.get(s, s) for s in caps.index]}).dropna(subset=["cap"])
    t = t.sort_values("cap", ascending=False)
    return t.loc[~t["who"].duplicated(), "cap"]


def weights(caps, limit=LIMIT, n=SIZE):
    """caps: Series {mã: vốn hóa}, mỗi công ty đã gộp về một mã."""
    return cap(caps.nlargest(n), limit)


def blend(core, names, share, limit=0.10):
    """share vốn cho `names` (chia đều, mỗi mã tối đa `limit` của phần này), chỗ trống trả về lõi."""
    each = pd.Series(share * min(limit, 1 / len(names)) if len(names) else 0.0, index=list(names), dtype=float)
    return (core * (1 - each.sum())).add(each, fill_value=0.0)
