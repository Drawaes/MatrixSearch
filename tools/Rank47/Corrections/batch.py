"""CUDA restarts for the same linear mode equations used by both CPU searches."""

import ctypes
from functools import cache
from pathlib import Path

import numpy as np

from exact import check


@cache
def native():
    path = Path(__file__).resolve().parents[3]/"bin"/"Release"/"net10.0"/"matrix_field.dll"
    library = ctypes.CDLL(str(path))
    fn = library.field_modes
    fn.argtypes = [ctypes.c_int]*6+[ctypes.c_uint]+[ctypes.c_void_p]*5
    fn.restype = ctypes.c_int
    return fn


def restarts(matrix, rhs, p, trials, rng):
    """Return full-mode deltas ordered by the sum across all RHSs."""
    n, k = matrix.shape
    sides = rhs.shape[1]
    check(1 <= trials <= 131072 and rhs.shape[0] == n, "Invalid CUDA mode budget")
    j, i = np.nonzero(matrix.T)
    offsets = np.r_[0, np.bincount(j, minlength=k).cumsum()].astype(np.int32)
    inv = np.array([0]+[pow(v, -1, p) for v in range(1, p)])
    values = matrix[i, j]
    terms = (256*i+16*values+inv[values]).astype(np.int32)
    b = np.ascontiguousarray(rhs.T, dtype=np.uint8)
    delta = np.empty((trials, sides, k), dtype=np.uint8)
    scores = np.empty((trials, sides), dtype=np.int32)
    rc = native()(p, n, k, sides, trials, 2, int(rng.integers(2**32)),
                  *(a.ctypes.data for a in (offsets, terms, b, delta, scores)))
    check(rc == 0, f"CUDA field mode error {rc}")
    return delta, scores


def shortlist(matrix, rhs, p, trials, rng):
    delta, scores = restarts(matrix, rhs, p, trials, rng)
    seen = set()
    for index in np.argsort(scores.sum(axis=1), kind="stable"):
        point = delta[index].T.astype(np.int64)
        key = point.tobytes()
        if key in seen:
            continue
        seen.add(key)
        error = (rhs-matrix @ point) % p
        check(np.array_equal(np.count_nonzero(error, axis=0), scores[index]), "CUDA mode replay failed")
        yield point, int(scores[index].sum())
        if len(seen) >= 8:
            break


def controls():
    rng = np.random.default_rng(47)
    for p in (7, 11, 13):
        for n, k, sides, count in ((256, 47, 16, 513), (4096, 90, 1, 33)):
            a = rng.integers(p, size=(n, k))
            a[rng.random(a.shape) < .89] = 0
            a[:, -1] = 0
            b = rng.integers(p, size=(n, sides))
            x, scores = restarts(a, b, p, count, rng)
            for step in range(0, count, 16):
                residual = (b-a @ x[step:step+16].transpose(0, 2, 1)) % p
                check(np.array_equal(np.count_nonzero(residual, axis=1), scores[step:step+16]),
                      "CUDA restart score mismatch")
            a = np.eye(n, k, dtype=np.int64)
            b = a @ rng.integers(p, size=(k, sides))
            check(next(shortlist(a, b, p, count, rng))[1] == 0, "Missed planted exact solve")
        # Dense coupled systems where no coordinate vote need be a descent.
        a = rng.integers(p, size=(47, 47))
        b = a @ rng.integers(p, size=(47, 16)) % p
        x, scores = restarts(a, b, p, 8, rng)
        check(not scores[1::2].any(), "Gaussian restart missed a consistent square system")
        check(not ((a @ x[1::2].astype(np.int64).transpose(0, 2, 1)-b) % p).any(),
              "Gaussian solution failed replay")
        print(f"p={p} sparse, planted and dense GPU mode checks passed")


if __name__ == "__main__":
    controls()
