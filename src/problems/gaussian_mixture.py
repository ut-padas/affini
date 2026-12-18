"""Two independently rotated Gaussian bumps with power-law precision on [-1, 1]^d."""

from functools import lru_cache

import numpy as np
from array_api_compat import array_namespace

from src import Array
from src.numerics import det_matmul


@lru_cache(maxsize=16)
def _components(d: int, b: float) -> tuple:
    """Generate the same two frames on every backend, independent of training seeds."""
    rng = np.random.default_rng(0)
    weights = np.arange(1, d + 1, dtype=float) ** -2.0
    components = []
    for centre in (-0.5, 0.5):
        frame, r = np.linalg.qr(rng.normal(size=(d, d)))
        frame *= np.where(np.diag(r) < 0, -1.0, 1.0)
        # A uniform cube point has variance 1/3 along every unit direction.
        shift = np.einsum("i,ij->j", np.full(d, centre), frame)
        scale = 2 * b / np.sum(weights * (1 / 3 + shift**2))
        components.append((centre, frame, scale * weights))
    return tuple(components)


def gaussian_mixture(X: Array, b: float = 7 / 3) -> Array:
    """Return one plus two unit-height bumps centred at ±(1/2,...,1/2), shape (N, 1).

    Each component has precision eigenvalues proportional to j^-2, scaled so its
    mean negative log height under uniform sampling on the cube is b.
    """
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(b) or b <= 0:
        raise ValueError("Expected an (N, d) batch with d >= 1 and a positive finite b.")
    xp = array_namespace(X)
    values = []
    for centre, frame, spectrum in _components(X.shape[1], b):
        if isinstance(X, np.ndarray):
            z = np.einsum("ij,jk->ik", X - centre, frame)
        else:
            z = det_matmul(X - centre, xp.asarray(frame))
        values.append(xp.exp(-0.5 * xp.sum(xp.asarray(spectrum) * z**2, axis=1, keepdims=True)))
    return 1 + (values[0] + values[1])
