import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("BACKTEST_CORE", ROOT / "cpp" / "build" / "backtest_core"))


@pytest.mark.skipif(not BINARY.exists(), reason="C++ binary not built (optional)")
def test_cpp_matches_python():
    spec = importlib.util.spec_from_file_location("compare_cpp", ROOT / "scripts" / "compare_cpp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.compare() < 1e-6
