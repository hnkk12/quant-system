"""Xếp hàng việc nặng giữa các tiến trình: `python -m lab.slot [--gpu] -- lệnh...`. Tối đa 3 việc CPU và 1 việc GPU cùng lúc.

Khóa file nên tiến trình chết thì chỗ tự trả lại.
"""
import msvcrt
import subprocess
import sys
import time
from pathlib import Path

from data.config import ROOT


def main(args):
    gpu = "--gpu" in args[:args.index("--")]
    folder = ROOT / ".cache" / "slots"
    folder.mkdir(parents=True, exist_ok=True)
    names = ["gpu"] if gpu else ["cpu0", "cpu1", "cpu2"]
    start = time.time()
    while True:
        for name in names:
            f = open(folder / name, "a+")
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                f.close()
                continue
            print(f"[slot {name}, chờ {time.time() - start:.0f}s]", flush=True)
            command = args[args.index("--") + 1:]
            if Path(command[0]).stem == "python":
                command[0] = sys.executable  # Windows không tự hiểu .venv/Scripts/python
            return subprocess.call(command)
        time.sleep(2)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
