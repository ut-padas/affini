"""Check the shifted mixture against its dense precision matrices and fixed 10-D values."""

import numpy as np
import pytest

from src import to_host, xp
from src.problems import gaussian_mixture


def test_gaussian_mixture_10d_reference_values_and_batch_independence():
    x = xp.asarray(np.array([np.zeros(10), np.full(10, -0.5), np.full(10, 0.5), np.linspace(-1, 1, 10)]))
    y = gaussian_mixture(x)
    assert y.shape == (4, 1)
    expected = [1.8925639460160297, 2.158482499394829, 2.0046842478773574, 1.4245027142365436]
    np.testing.assert_allclose(to_host(y[:, 0]), expected, rtol=1e-12)
    np.testing.assert_array_equal(to_host(y[1:]), to_host(gaussian_mixture(x[1:])))


@pytest.mark.parametrize("d,b", [(1, 7 / 3), (5, 1.5), (10, 7 / 3)])
def test_gaussian_mixture_normalizes_each_precision_matrix(d, b):
    x = np.random.default_rng(1).uniform(-1, 1, (50, d))
    rng = np.random.default_rng(0)
    expected = np.ones(len(x))
    for sign in (-1, 1):
        mu = np.full(d, sign / 2)
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        precision = np.einsum("ij,j,kj->ik", q, np.arange(1, d + 1, dtype=float) ** -2, q)
        precision *= 2 * b / (np.trace(precision) / 3 + mu @ precision @ mu)
        expected += np.exp(-0.5 * np.einsum("ni,ij,nj->n", x - mu, precision, x - mu))
    np.testing.assert_allclose(to_host(gaussian_mixture(xp.asarray(x), b)), expected[:, None], rtol=1e-12)


@pytest.mark.parametrize("b", [0, -1, np.inf, np.nan])
def test_gaussian_mixture_rejects_invalid_scale(b):
    with pytest.raises(ValueError, match="positive finite"):
        gaussian_mixture(xp.zeros((1, 10)), b)
