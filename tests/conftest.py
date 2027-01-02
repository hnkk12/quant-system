import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # trước khi nạp numpy

import shutil

import pytest

from data.config import ROOT
from data.io import write_table
from tests.sample import make_sample


def pytest_configure(config):
    # mỗi phiên pytest một thư mục tạm riêng trong dự án, để hai phiên chạy cùng lúc không xóa của nhau
    (ROOT / ".cache" / "pytest").mkdir(parents=True, exist_ok=True)
    if not config.option.basetemp:  # tiến trình con của xdist đã được phiên chính cấp
        config.option.basetemp = str(ROOT / ".cache" / "pytest" / str(os.getpid()))
        config._own_basetemp = config.option.basetemp


def pytest_unconfigure(config):
    if getattr(config, "_own_basetemp", None):
        shutil.rmtree(config._own_basetemp, ignore_errors=True)


@pytest.fixture
def sample():
    return make_sample()


@pytest.fixture
def sample_dir(tmp_path, monkeypatch, sample):
    """QF_DATA_DIR tạm chứa dữ liệu GIẢ."""
    monkeypatch.setenv("QF_DATA_DIR", str(tmp_path))
    for name, df in sample.items():
        write_table(df, name)
    return tmp_path
