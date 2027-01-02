import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(name):
    with open(ROOT / "config" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir():
    return Path(os.environ.get("QF_DATA_DIR") or ROOT / "data")


def is_real_data_dir():
    """QF_DATA_DIR có phải thư mục dữ liệu của dự án (data/ ở gốc repo chính, kể cả khi chạy từ .wt/<nhánh>)."""
    main = ROOT.parents[1] if ROOT.parent.name == ".wt" else ROOT
    return data_dir().resolve() == (main / "data").resolve()


def cache_dir():
    return data_dir().parent / ".cache"
