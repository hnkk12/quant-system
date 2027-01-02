"""Tải HTTP có giới hạn tốc độ, thử lại, ghi nguyên tử và manifest. File đã có thì không tải lại."""
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import data_dir

USER_AGENT = "quant-research-tool/0.1"
_lock = threading.Lock()
_local = threading.local()
_next_slot = {}
_fetched = None


def raw_dir():
    return data_dir() / "raw"


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def _throttle(host, per_second):
    with _lock:
        slot = max(time.monotonic(), _next_slot.get(host, 0))
        _next_slot[host] = slot + 1 / per_second
    time.sleep(max(0, slot - time.monotonic()))


def get(url, per_second=20, user_agent=USER_AGENT, tries=5, params=None):
    """bytes, hoặc None nếu 404."""
    host = url.split("/")[2]
    for i in range(tries):
        _throttle(host, per_second)
        try:
            r = _session().get(url, params=params, timeout=60, headers={"User-Agent": user_agent})
        except requests.RequestException as e:
            err = type(e).__name__
        else:
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            err = f"HTTP {r.status_code}"
            if r.status_code in (403, 451):
                break
            if r.status_code in (418, 429):
                time.sleep(int(r.headers.get("Retry-After", 30)))
        time.sleep(2 ** i)
    raise RuntimeError(f"Tải lỗi {url}: {err}")


def _manifest():
    """đường dẫn tương đối -> ngày (UTC) tải gần nhất."""
    global _fetched
    if _fetched is None or _fetched[0] != raw_dir():
        seen = {}
        for path in sorted((raw_dir() / "manifest").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # dòng hỏng do tiến trình bị ngắt: coi như chưa tải
                seen[rec["path"]] = rec["fetched_at"][:10]
        _fetched = (raw_dir(), seen)
    return _fetched[1]


def today():
    return datetime.now(timezone.utc).date().isoformat()


def is_fresh(rel, refresh):
    """refresh=False: file bất biến, có là đủ. True: nguồn thay đổi, tải lại nếu chưa tải trong ngày."""
    if not (raw_dir() / rel).exists():
        return False
    return not refresh or _manifest().get(rel) == today()


def save(rel, content, source):
    path = raw_dir() / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(content)
    os.replace(tmp, path)
    record(rel, source, content)
    return path


def record(rel, source, content):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = json.dumps({"path": rel, "source": source, "fetched_at": stamp,
                       "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)})
    with _lock:
        _manifest()[rel] = stamp[:10]
        log = raw_dir() / "manifest" / f"{rel.split('/')[0]}.jsonl"  # mỗi nguồn một file
        log.parent.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def fetch(rel, url, refresh=False, **kw) -> Path | None:
    if is_fresh(rel, refresh):
        return raw_dir() / rel
    content = get(url, **kw)
    return None if content is None else save(rel, content, url)
