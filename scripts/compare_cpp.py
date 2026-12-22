"""Check that the C++ loop (cpp/backtest_core) reproduces the Python backtest.

Build first:  cmake -S cpp -B cpp/build && cmake --build cpp/build
Then run:     python scripts/compare_cpp.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fbt.backtest import BacktestConfig, run_backtest, target_positions  # noqa: E402
from fbt.contracts import get_spec  # noqa: E402
from fbt.data import build_continuous, make_synthetic_contracts  # noqa: E402
from fbt.signals import ewmac_forecast  # noqa: E402

BINARY = Path(os.environ.get("BACKTEST_CORE", ROOT / "cpp" / "build" / "backtest_core"))


def compare(binary: Path = BINARY, seed: int = 3) -> float:
    spec = get_spec("MES")
    cont = build_continuous(make_synthetic_contracts(spec, start="2012-01-01", end="2024-12-31",
                                                     seed=seed), spec)
    cfg = BacktestConfig()
    fc = ewmac_forecast(cont["close"], 16, 64)
    t0 = time.perf_counter()
    py = run_backtest(cont, fc, spec, cfg).daily
    t_py = time.perf_counter() - t0
    ideal, avg = target_positions(cont, fc.reindex(cont.index), spec, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
        pd.DataFrame({"open": cont["open"], "close": cont["close"], "roll": cont["roll"].astype(int),
                      "ideal": ideal.fillna(0.0), "avg_pos": avg.fillna(0.0)}).to_csv(
            inp, index=False, float_format="%.12g")
        t0 = time.perf_counter()
        subprocess.run([str(binary), str(inp), str(outp), str(spec.multiplier),
                        str(cfg.costs.per_contract(spec)), str(cfg.buffer)], check=True,
                       capture_output=True)
        t_cpp = time.perf_counter() - t0
        cpp = pd.read_csv(outp)
    np.testing.assert_array_equal(cpp["position"].to_numpy(), py["position"].to_numpy())
    diff = float(np.max(np.abs(cpp["pnl"].to_numpy() - py["pnl"].to_numpy())))
    print(f"days={len(py)}  max |pnl diff| = ${diff:.2e}  python loop {t_py * 1e3:.0f} ms, "
          f"C++ incl. file I/O {t_cpp * 1e3:.0f} ms")
    return diff


if __name__ == "__main__":
    if not BINARY.exists():
        sys.exit(f"Build the C++ binary first: {BINARY} not found")
    assert compare() < 1e-6
    print("C++ and Python results match.")
