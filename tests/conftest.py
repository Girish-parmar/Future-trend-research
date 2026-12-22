import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fbt.contracts import get_spec  # noqa: E402
from fbt.data import build_continuous, make_synthetic_contracts  # noqa: E402


@pytest.fixture(scope="session")
def spec():
    return get_spec("MES")


@pytest.fixture(scope="session")
def raw(spec):
    return make_synthetic_contracts(spec, start="2015-01-01", end="2019-12-31", seed=42)


@pytest.fixture(scope="session")
def cont(raw, spec):
    return build_continuous(raw, spec)
