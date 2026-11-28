"""Vector normalization and cosine similarity over grounded coordinates."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

_EPS = 1e-6


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1] (0.0 if either vector has zero norm)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def standardize(P: np.ndarray) -> np.ndarray:
    """Per-axis z-score: (x - mean) / std."""
    mu = P.mean(axis=0)
    sd = P.std(axis=0)
    sd[sd < _EPS] = 1.0
    return (P - mu) / sd


def minmax_bound(P: np.ndarray) -> np.ndarray:
    """Per-axis affine map to [-1, 1]."""
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    rng = hi - lo
    rng[rng < _EPS] = 1.0
    return 2.0 * (P - lo) / rng - 1.0


def center(P: np.ndarray) -> np.ndarray:
    """Subtract the corpus-mean coordinate."""
    return P - P.mean(axis=0)


def tanh_standardize(P: np.ndarray) -> np.ndarray:
    """Z-score then squash to [-1, 1] with tanh."""
    return np.tanh(standardize(P))


DEFAULT_NORMALIZATION = "tanh"

_TRANSFORMS = {
    "raw": lambda P: P,
    "standardize": standardize,
    "minmax": minmax_bound,
    "center": center,
    "tanh": tanh_standardize,
}


def normalize_matrix(P: np.ndarray, kind: str = "standardize") -> np.ndarray:
    if kind not in _TRANSFORMS:
        raise ValueError(f"unknown normalization {kind!r}; pick {sorted(_TRANSFORMS)}")
    return _TRANSFORMS[kind](P)


def normalize_coords(coord: Dict[str, np.ndarray], kind: str = "standardize") -> Dict[str, np.ndarray]:
    """Normalize a word->vector mapping, fit on its own corpus."""
    words: List[str] = list(coord)
    P = np.stack([coord[w] for w in words])
    Pn = normalize_matrix(P, kind)
    return {w: Pn[i] for i, w in enumerate(words)}
