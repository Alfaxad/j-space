"""Deterministic clean-room nonnegative gradient pursuit.

Dictionary rows are L2-normalized atoms in residual-stream coordinates.  The
implementation is intentionally small and auditable; SciPy's Lawson-Hanson
NNLS solver performs the active-set refit after each greedy selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class PursuitResult:
    active_indices: tuple[int, ...]
    coefficients: np.ndarray
    reconstruction: np.ndarray
    remainder: np.ndarray
    explained_squared_norm: float
    iterations: int


def normalize_dictionary(dictionary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(dictionary, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("dictionary must be rank two")
    norms = np.linalg.norm(matrix, axis=1).astype(np.float32)
    normalized = np.zeros_like(matrix)
    nonzero = norms > 0
    normalized[nonzero] = matrix[nonzero] / norms[nonzero, None]
    return normalized, norms


def nonnegative_gradient_pursuit(
    dictionary: np.ndarray,
    target: np.ndarray,
    *,
    k: int = 25,
    correlation_rtol: float = 1e-7,
    nnls_atol: float = 1e-8,
) -> PursuitResult:
    """Greedily select positive residual correlations and refit with NNLS.

    Ties are deterministic because ``np.argmax`` returns the lowest dictionary
    row and active rows are masked.  The stopping threshold scales with target
    norm and is declared explicitly for reproducibility.
    """
    if k < 0:
        raise ValueError("k must be nonnegative")
    atoms, _ = normalize_dictionary(dictionary)
    vector = np.asarray(target, dtype=np.float32)
    if vector.ndim != 1 or vector.shape[0] != atoms.shape[1]:
        raise ValueError("target shape does not match dictionary width")
    threshold = correlation_rtol * max(float(np.linalg.norm(vector)), 1.0)
    active: list[int] = []
    coefficients = np.empty(0, dtype=np.float32)
    remainder = vector.copy()

    for _ in range(min(k, atoms.shape[0])):
        correlations = atoms @ remainder
        if active:
            correlations[np.asarray(active)] = -np.inf
        selected = int(np.argmax(correlations))
        if not np.isfinite(correlations[selected]) or correlations[selected] <= threshold:
            break
        active.append(selected)
        active_matrix = atoms[np.asarray(active)].T.astype(np.float64)
        fit = lsq_linear(
            active_matrix,
            vector.astype(np.float64),
            bounds=(0.0, np.inf),
            method="bvls",
            tol=nnls_atol,
            max_iter=max(100, 3 * len(active)),
        )
        if not fit.success:
            raise RuntimeError(f"active-set NNLS did not converge: {fit.message}")
        coefficients = fit.x.astype(np.float32)
        remainder = vector - coefficients @ atoms[np.asarray(active)]

    reconstruction = vector - remainder
    target_sq = float(vector @ vector)
    remainder_sq = float(remainder @ remainder)
    explained = 0.0 if target_sq == 0 else 1.0 - remainder_sq / target_sq
    return PursuitResult(
        active_indices=tuple(active),
        coefficients=coefficients,
        reconstruction=reconstruction.astype(np.float32),
        remainder=remainder.astype(np.float32),
        explained_squared_norm=explained,
        iterations=len(active),
    )
