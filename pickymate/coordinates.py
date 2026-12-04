"""Explicit external XYZ indexing; internal coordinates are zero-based."""
import numpy as np

def normalize(coords, shape, base=0):
    if base not in (0, 1):
        raise ValueError("Coordinate base must be 0 or 1.")
    a = np.asarray(coords, dtype=float)
    if a.size == 0: a = a.reshape(0, 3)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Expected Nx3 XYZ coordinates.")
    a = a - base
    shape = np.asarray(shape)
    if shape.shape != (3,) or not np.isfinite(shape).all() or np.any(shape <= 0) or np.any(shape != np.rint(shape)):
        raise ValueError("Expected three positive integer volume dimensions.")
    if not np.isfinite(a).all():
        raise ValueError("Non-finite particle coordinates.")
    rounded = np.rint(a)
    bad = np.any((rounded < 0) | (rounded >= shape), axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} particle coordinates outside volume after base-{base} conversion; first invalid XYZ: {a[bad][0].tolist()}. Check coordinate base and binning. No particles imported or clipped.")
    return a
