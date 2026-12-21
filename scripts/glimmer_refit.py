"""Calibrated affine refits for the three-bit Glimmer feed-forward rows."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np

from scripts import glimmer_select as gs
from scripts import glimmer_study as gl

CPP = gl.hub.ROOT / "native/glimmer_refit.cpp"


class Refit:
    def __init__(self, folder: Path):
        target = folder / "refit.dylib"
        if target.exists():
            raise FileExistsError(target)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(CPP),
                "-o",
                str(target),
            ],
            check=True,
        )
        self.fn = ct.CDLL(str(target.resolve())).gl_refit
        self.fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        self.fn.restype = ct.c_int

    def __call__(self, raw, z):
        z = np.ascontiguousarray(z, dtype=np.float32)
        if z.shape != (gs.WIDTH,) or not np.isfinite(z).all() or z.min() < 0 or not z.mean() > 0:
            raise ValueError("Invalid calibration energy")
        energy = np.ascontiguousarray(0.08 + z / z.mean(), dtype=np.float32)
        rows = np.frombuffer(raw, "u1").reshape(-1, gs.WIDTH // 256 * 144).copy()
        if self.fn(rows.ctypes.data, len(rows), gs.WIDTH, energy.ctypes.data) != 0:
            raise ValueError("Invalid QAT matrix")
        return rows.reshape(-1)
