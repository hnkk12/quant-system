"""Sổ thành tích chỉ thêm. Mỗi dòng mang mã băm của dòng trước, nên sửa, xóa hay chèn dòng cũ đều làm gãy chuỗi.

Giới hạn: người viết lại TOÀN BỘ sổ vẫn tạo được chuỗi mới; muốn chặn cả việc đó thì commit và push sổ lên git,
để có dấu thời gian nằm ngoài máy này.
"""
import csv
import hashlib
import io as text_io
from pathlib import Path

import pandas as pd

FIELDS = ["seq", "recorded", "kind", "date", "book", "value", "nav", "note", "prev", "hash"]
GENESIS = "0" * 64


class Broken(RuntimeError):
    pass


def _digest(row):
    return hashlib.sha256("|".join(str(row[f]) for f in FIELDS[:-1]).encode("utf-8")).hexdigest()


def read(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(rows):
    """Ném Broken tại dòng đầu tiên không khớp."""
    prev = GENESIS
    for i, r in enumerate(rows):
        if r["seq"] != str(i) or r["prev"] != prev or _digest(r) != r["hash"]:
            raise Broken(f"sổ thành tích bị sửa ở dòng {i + 1} ({r.get('date')}, {r.get('book')})")
        prev = r["hash"]
    return len(rows)


def append(path, items, now=None):
    """items: dict có kind, date, book, value, nav, note. Kiểm cả chuỗi trước khi thêm."""
    path = Path(path)
    rows = read(path)
    verify(rows)
    now = now or pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    prev, out = rows[-1]["hash"] if rows else GENESIS, text_io.StringIO()
    writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
    if not rows:
        writer.writeheader()
    for i, item in enumerate(items, len(rows)):
        row = {"seq": str(i), "recorded": now, "prev": prev} | {k: str(item.get(k, "")) for k in ("kind", "date", "book", "value", "nav", "note")}
        row["hash"] = prev = _digest(row)
        writer.writerow(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(out.getvalue())
    return len(items)


def weights_digest(weights):
    """Mã băm của một danh mục, để sổ khóa luôn cả file tỷ trọng."""
    return hashlib.sha256("|".join(f"{s}:{w:.6f}" for s, w in sorted(weights.items())).encode()).hexdigest()
