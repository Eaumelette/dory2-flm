import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONV_DIR = ROOT / "src" / "converter"


@pytest.fixture(autouse=True)
def _converter_cwd(monkeypatch):
    """The converter resolves `configs/...` relative to the current directory."""
    monkeypatch.chdir(CONV_DIR)
    if str(CONV_DIR) not in sys.path:
        sys.path.insert(0, str(CONV_DIR))
    yield
