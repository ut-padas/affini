"""
The function fitted on each cluster (leaf) of either plan, AFINNI or ART.

A ``LocalModel`` owns four things:

- ``fit``: fit the model on every cluster of a batch at once. The refinement loop
  evaluates the fitted model at the cluster's points for the acceptance test.
- ``finalize`` (optional): extra parameters computed only for *accepted* clusters,
  after the acceptance test (e.g. the Hessian of a second-order Taylor model).
  They are used at inference but not by the acceptance test.
- ``evaluate``: evaluate the models at given points, used both for the acceptance
  test during training and for inference;
- ``columns``: every per-cluster parameter stored for accepted clusters, i.e. the
  keys returned by ``fit`` plus those returned by ``finalize``.

Adding a model (e.g. a local quadratic or kernel ridge regression) means writing
one subclass and registering it in ``LOCAL_MODELS``; the refinement loop, output
buffers, MPI gathering, prediction and ``AdaptiveSurrogate.save_model``/``load_model``
only see the columns it declares. A model declares the data it needs with
``needs_centroid_value`` (f at the centroids, ``ClusterFitData.f_c``),
``needs_centroid_grad`` (gradients at the centroids, ``ClusterFitData.g_c``) and
``needs_point_grad`` (gradients at every point, ``ClusterFitData.G``); the loop
evaluates and carries gradients only when the model or the split strategy needs
them. AFINNI always evaluates ``f_c`` (it stores it as column ``"f"``);
ART evaluates it only when some component declares it. ``settings()`` returns the constructor arguments, so a saved model can be
rebuilt by name.

Performance contract: ``fit``, ``finalize`` and ``evaluate`` are fully vectorized
over all clusters / points in one call, with no Python loops over points or
clusters, and keep arrays on the active backend (``xp``). ``evaluate`` accepts
``cluster_ids`` of shape (N,) (one cluster per point, in training) or (n, k) (k
candidate clusters per query, at inference); in the (n, k) case ``X`` stays
(n, d) and is broadcast, never copied k times.

Besides a model's own parameters, ``evaluate`` may read the columns every
cluster stores: ``"centroids"`` (K, d) and ``"f"`` (K, fd), the function value at
the centroid. Those names, and ``"trust_matrix"``, ``"E_cluster_abs"``, ``"E_cluster_rel"`` and
``"counts"``, are reserved (``SHARED_COLUMNS``).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from src import IS_CUPY_BACKEND, Array, to_host, xp
from src.components.modes import SurrogateMode
from src.components.registry import ComponentSpec, Registry
from src.core.clusters import ParamSpec
from src.numerics import (
    TINY_EPS,
    count_groups,
    det_einsum,
    det_matmul,
    grouped_cross,
    lstsq_auto,
    reduce_max_1d,
    reduce_sum_1d,
    repeats,
    run_fused_cross_cov,
    run_fused_stats,
    segment_cross,
    solve_regularized_covariance_inplace,
    spd_solve,
    symmetric_point_covariance,
)


@dataclass
class ClusterFitData:
    """A batch of clusters to fit, stored contiguously on the device."""

    X: Array  # (N, d) points
    F: Array  # (N, fd) function values
    G: Array | None  # (N, fd, d) gradients, when carried per point
    labels: Array  # (N,) cluster index of every point
    starts: Array  # (K,) first row of every cluster
    counts: Array  # (K,) points per cluster
    centroids: Array  # (K, d) the cluster centres c (means of their points)
    f_c: Array  # (K, fd) f at the centroids
    g_c: Array | None  # (K, fd, d) gradient at the centroids, if evaluated
    trust_matrix: Array | None = None  # (K, d, d), in finalize when the model needs_trust_matrix


class LocalModel(ABC):
    """
    The form of the approximation f_hat_c used on each leaf cluster c
    (constant, Taylor, affine least squares, ...).

    An instance holds no per-cluster state: ``fit`` fits K clusters at once and
    returns their parameters stacked along a leading (K,) axis, and ``evaluate``
    evaluates each point with the parameters of the cluster it is assigned to,
    so training and inference stay vectorized over clusters.
    """

    name: str
    needs_centroid_value: bool = True  # fit/evaluate read ClusterFitData.f_c (column "f")
    needs_centroid_grad: bool = False  # fit/evaluate need ClusterFitData.g_c
    needs_point_grad: bool = False  # fit/finalize need ClusterFitData.G
    needs_trust_matrix: bool = False  # finalize reads ClusterFitData.trust_matrix (computed even when not stored)
    # Whether deploy_leaves re-tests a leaf with its finalized model and splits it if that fails.
    # Off for a model whose finalize only fits what fit left over (KRREnrichedModel).
    retest_after_finalize: bool = True
    # Whether ``fit`` is a least-squares fit in one basis, linear in ``F`` and output by output, so that
    # fitting it to a matrix of columns projects them onto the basis (KRREnrichedModel's krr-poly fit).
    linear_least_squares: bool = False

    # ART's split search fits children in ``features``; True means they need
    # node-centred, radius-scaled coordinates (products of raw coordinates in a small deep
    # cell are nearly constant columns), False that the raw normalized ``u`` is used.
    centred_features: bool = False

    def settings(self) -> dict:
        """Constructor arguments, so ``LOCAL_MODELS.create((name, settings))`` rebuilds it."""
        return {}

    def n_features(self, d: int) -> int:
        """Coefficients per output; ART sizes each node's sample (``multiplier x this``, as in the reference ART) and children by it."""
        return d + 1

    def features(self, Z: Array) -> Array:
        """The model's basis at ``Z`` (..., d), the space ART's split search fits children in."""
        return xp.concatenate([Z, xp.ones(Z.shape[:-1] + (1,))], axis=-1)

    @abstractmethod
    def columns(self, d: int, fd: int) -> dict[str, ParamSpec]:
        """Per-cluster parameters stored for every accepted cluster (fit + finalize)."""

    @abstractmethod
    def fit(self, data: ClusterFitData) -> dict[str, Array]:
        """Fit every cluster; returns parameters with a leading (K,) axis."""

    def finalize(self, data: ClusterFitData, params: dict[str, Array]) -> dict[str, Array]:
        """
        Extra parameters of *accepted* clusters, computed after the acceptance test.

        ``data`` holds only the accepted clusters and ``params`` their ``fit``
        output. Returns the columns not produced by ``fit`` (none by default); a column of
        ``fit`` it also returns replaces the fitted one in the deployed leaf.
        """
        return {}

    @abstractmethod
    def evaluate(self, params: dict[str, Array], X: Array, cluster_ids: Array) -> Array:
        """
        Evaluate cluster ``cluster_ids[i]``'s model at ``X[i]``.

        ``cluster_ids`` (N,) with ``X`` (N, d) returns (N, fd); ``cluster_ids``
        (n, k) with ``X`` (n, d) returns (n, k, fd). ``params`` holds this model's
        parameters plus the shared ``"centroids"`` and ``"f"`` columns. The
        acceptance test passes only the ``fit`` output, so columns added by
        ``finalize`` may be absent.
        """


LOCAL_MODELS: Registry[LocalModel] = Registry("local model", LocalModel)

# How the least-squares models solve: "tikhonov" with their fixed ridge, by Cholesky (AFINNI);
# "lstsq" without one, as the reference ART does (``lstsq_auto``). ART selects it through
# ``ARTSettings.leaf_fit``.
FIT_METHODS = ("tikhonov", "lstsq")


def check_fit_method(fit: str) -> str:
    if fit not in FIT_METHODS:
        raise ValueError(f"fit must be one of {FIT_METHODS}; got {fit!r}.")
    return fit


@LOCAL_MODELS.register
class ConstantModel(LocalModel):
    """f_hat(x) = f(c): nearest-neighbor interpolation (``NEAREST_NEIGHBOR``)."""

    name = "constant"

    def columns(self, d, fd):
        return {}

    def fit(self, data):
        return {}

    def evaluate(self, params, X, cluster_ids):
        return params["f"][cluster_ids]


def lsq_hessians(
    X: Array, G: Array, centroids: Array, g_c: Array, labels: Array, counts: Array
) -> Array:
    """
    Symmetric Hessian H (K, fd, d, d) of every output component of each cluster,
    fitted by least squares to the gradient residuals ``G - g_c`` of that
    component: ``C H_j + H_j C = S_j`` (see ``lsq_hessian_in_eigenbasis``), with
    ``C`` the cluster's point covariance. Used as the second-order Taylor term.
    """
    K = len(counts)
    d, fd = X.shape[1], G.shape[1]
    Cov = symmetric_point_covariance(X, centroids, labels, K)
    dvals, U = xp.linalg.eigh(Cov)
    dvals = xp.maximum(dvals, TINY_EPS)
    denom = dvals[:, :, None] + dvals[:, None, :]  # (K, d, d)

    Hs = xp.empty((K, fd, d, d), dtype=xp.float64)
    # One output component at a time, to keep the gradient interaction small.
    for j in range(fd):
        ac = xp.full(K, j, dtype=xp.int32)
        _, E_j = run_fused_stats(
            X, centroids, labels, K, d, fd, ac, G=G, g_mus=g_c, calc_E=True
        )
        S_j = E_j + E_j.transpose(0, 2, 1)
        F_mat = det_matmul(det_matmul(U.transpose(0, 2, 1), S_j), U) / denom  # H_j in the eigenbasis of C
        H_j = det_matmul(det_matmul(U, F_mat), U.transpose(0, 2, 1))
        Hs[:, j] = 0.5 * (H_j + H_j.transpose(0, 2, 1))
    return Hs


@LOCAL_MODELS.register
class TaylorModel(LocalModel):
    """
    f_hat_j(x) = f_j(c) + g_j(c) (x - c)  [+ 0.5 (x - c)^T H_j (x - c) if ``second_order``].

    Uses the gradient at the centroid (``TAYLOR_*`` modes). With ``second_order``,
    every output component ``j`` gets its own Hessian ``H_j``, column ``"H"`` of
    shape (fd, d, d), fitted to the per-point gradients of accepted clusters in
    ``finalize``: it is not part of the acceptance test, and it needs gradients at
    every point.
    """

    name = "taylor"
    needs_centroid_grad = True

    def __init__(self, second_order: bool = False):
        self.second_order = bool(second_order)

    @property
    def needs_point_grad(self) -> bool:
        return self.second_order

    def settings(self):
        return {"second_order": self.second_order}

    def columns(self, d, fd):
        cols = {"g": ParamSpec((fd, d))}
        if self.second_order:
            cols["H"] = ParamSpec((fd, d, d))
        return cols

    def fit(self, data):
        assert data.g_c is not None, "TaylorModel needs the gradient at the centroids"
        return {"g": data.g_c}

    def finalize(self, data, params):
        """Per-output Hessians of accepted clusters; needs ``data.G``."""
        if not self.second_order:
            return {}
        if data.G is None:
            raise RuntimeError("A second-order TaylorModel needs gradients at every point.")
        return {
            "H": lsq_hessians(
                data.X, data.G, data.centroids, data.g_c, data.labels, data.counts
            )
        }

    def evaluate(self, params, X, cluster_ids):
        """First-order prediction, plus the quadratic term when an ``"H"`` column is present."""
        f = params["f"][cluster_ids]
        g = params["g"][cluster_ids]
        c = params["centroids"][cluster_ids]
        if "H" in params and params["H"].ndim != 4:
            raise ValueError(
                f"Taylor Hessians must have shape (K, fd, d, d); got {params['H'].shape}."
            )
        if cluster_ids.ndim == 1:
            dx = X - c
            out = f + det_einsum("nmd,nd->nm", g, dx)
            if "H" in params:
                H = params["H"][cluster_ids]  # (N, fd, d, d)
                out = out + 0.5 * xp.einsum("nc,nfcd,nd->nf", dx, H, dx)
            return out
        dx = X[:, None, :] - c
        out = f + xp.einsum("nkfd,nkd->nkf", g, dx)
        if "H" in params:
            H = params["H"][cluster_ids]  # (n, k, fd, d, d)
            out += 0.5 * xp.einsum("nkc,nkfcd,nkd->nkf", dx, H, dx)
        return out


@LOCAL_MODELS.register
class AffineLSQModel(LocalModel):
    """
    f_hat(x) = A x + b, a least-squares fit to the cluster's points (``AFFINE_*`` modes; the
    companion's ``f_hat(x) = w^T (x - c) + b``). ``fit="tikhonov"`` adds the adaptive ridge
    ``1e-8 tr(Sigma)`` of Equation (3) of the AFINNI manuscript, which biases the slope across
    a thin cluster by about ``1e-8 * aspect^2``; ``fit="lstsq"`` solves without it
    (``lstsq_auto``). Column ``"A_fit"`` (fd, d) holds one row ``w^T`` per output component;
    column ``"b_fit"`` is the intercept at the origin, not at the centroid: ``b_fit = b - w^T c``,
    with the companion's ``b`` the fit's value at ``c``.
    """

    name = "affine_lsq"
    needs_centroid_value = False
    linear_least_squares = True

    def __init__(self, fit: str = "tikhonov"):
        self.fit_method = check_fit_method(fit)

    def settings(self):
        return {"fit": self.fit_method}

    def columns(self, d, fd):
        return {"A_fit": ParamSpec((fd, d)), "b_fit": ParamSpec((fd,))}

    def fit(self, data):
        K, (_, d), fd = len(data.counts), data.X.shape, data.F.shape[1]
        mean_F = reduce_sum_1d(data.F, data.starts) / data.counts[:, None]  # (K, fd)
        auto_cov, _ = run_fused_stats(
            data.X, data.centroids, data.labels, K, d, fd, None, calc_E=False
        )  # (K, d, d)
        cross_cov = run_fused_cross_cov(
            data.X, data.F, data.centroids, mean_F, data.labels, K, d, fd
        )  # (K, d, fd)
        if self.fit_method == "lstsq":  # centred rows: the scatter and cross products are their normal equations
            dX = data.X - data.centroids[data.labels]
            dF = data.F - mean_F[data.labels]
            A_T = lstsq_auto(auto_cov, cross_cov, dX, dF, data.starts, data.counts)
        else:
            A_T = solve_regularized_covariance_inplace(auto_cov, cross_cov, d, fd)
        del auto_cov
        A = A_T.transpose(0, 2, 1)  # (K, fd, d)
        b = mean_F - det_einsum("kfd,kd->kf", A, data.centroids)  # (K, fd)
        return {"A_fit": A, "b_fit": b}

    def evaluate(self, params, X, cluster_ids):
        A = params["A_fit"][cluster_ids]
        b = params["b_fit"][cluster_ids]
        if cluster_ids.ndim == 1:
            return b + det_einsum("nfd,nd->nf", A, X)
        return xp.einsum("nkfd,nd->nkf", A, X) + b


@LOCAL_MODELS.register
class QuadraticLSQModel(LocalModel):
    """
    f_hat(x) = a full quadratic polynomial (ART's degree-2 leaves, ``(d+1)(d+2)/2``
    coefficients per output) in ``z = (x - c) / s``, fitted by least squares: ``fit="tikhonov"``
    with a tiny fixed ridge (1e-10 of the Gram's mean diagonal), ``fit="lstsq"`` without one
    (``lstsq_auto``). ``c`` is the cluster centroid and ``s`` its RMS radius; they only
    condition the fit, since the space of quadratics does not change under them. Feature count
    grows as ``d^2 / 2``: meant for low dimension.
    """

    name = "quadratic_lsq"
    needs_centroid_value = False
    linear_least_squares = True
    centred_features = True

    def __init__(self, fit: str = "tikhonov"):
        self.fit_method = check_fit_method(fit)

    def settings(self):
        return {"fit": self.fit_method}

    def columns(self, d, fd):
        return {"coef": ParamSpec((fd, self.n_features(d))), "radius": ParamSpec(())}

    def n_features(self, d):
        return (d + 1) * (d + 2) // 2

    def features(self, Z):
        d = Z.shape[-1]
        i, j = np.triu_indices(d)
        return xp.concatenate([xp.ones(Z.shape[:-1] + (1,)), Z, Z[..., i] * Z[..., j]], axis=-1)

    def fit(self, data):
        diff = data.X - data.centroids[data.labels]
        radius = xp.sqrt(reduce_sum_1d(xp.sum(diff**2, axis=1), data.starts) / data.counts)
        radius = xp.where(radius > 0, radius, 1.0)
        Phi = self.features(diff / radius[data.labels][:, None])
        if IS_CUPY_BACKEND:  # reproducible, batch-independent sums (cuBLAS batching is neither)
            G = segment_cross(Phi, Phi, data.starts, data.counts, symmetric=True)
            B = segment_cross(Phi, data.F, data.starts, data.counts)
        else:
            groups = count_groups(data.counts, data.starts)
            P_g = [Phi[rows] for _, rows in groups]
            G = grouped_cross(groups, P_g, P_g)
            B = grouped_cross(groups, P_g, [data.F[rows] for _, rows in groups])
        p = Phi.shape[1]
        if self.fit_method == "lstsq":
            return {"coef": xp.swapaxes(lstsq_auto(G, B, Phi, data.F, data.starts, data.counts), 1, 2), "radius": radius}
        lam = 1e-10 * xp.trace(G, axis1=1, axis2=2) / p + 1e-300
        # spd_solve: on the GPU its bits do not depend on the batch (a batched linalg.solve picks its
        # algorithm by batch count, so cold and warm runs fitted different coefficients); NumPy: linalg.solve
        beta = spd_solve(G + lam[:, None, None] * xp.eye(p), B)  # (K, p, fd)
        return {"coef": xp.swapaxes(beta, 1, 2), "radius": radius}

    def evaluate(self, params, X, cluster_ids):
        c, s = params["centroids"][cluster_ids], params["radius"][cluster_ids]
        Xb = X if cluster_ids.ndim == 1 else X[:, None, :]
        Phi = self.features((Xb - c) / s[..., None])
        if IS_CUPY_BACKEND and cluster_ids.ndim == 1:  # training: batch-independent bits
            return det_einsum("nfp,np->nf", params["coef"][cluster_ids], Phi)
        return xp.einsum("...fp,...p->...f", params["coef"][cluster_ids], Phi)


# Kernels of KRREnrichedModel, as functions of q = (x - y)^T T (x - y), the squared distance in the
# leaf's trust metric (T scaled so the leaf's farthest point from its centroid is at distance 1).
# Each has k(0) = 1, which the pivoted Cholesky of finalize relies on. finalize fits with these;
# prediction evaluates the same formulas compiled (KRR_KERNEL_IDS).
KRR_KERNELS = {
    "gaussian": lambda q: xp.exp(-0.5 * q),
    "matern32": lambda q: (1.0 + np.sqrt(3.0) * xp.sqrt(q)) * xp.exp(-np.sqrt(3.0) * xp.sqrt(q)),
    "matern52": lambda q: (1.0 + np.sqrt(5.0) * xp.sqrt(q) + (5.0 / 3.0) * q) * xp.exp(-np.sqrt(5.0) * xp.sqrt(q)),
}
# Their ids in the compiled correction (kernels/krr.cu, _cpu_krr_correction), which repeat the formulas.
KRR_KERNEL_IDS = {"gaussian": 0, "matern32": 1, "matern52": 2}
_CPU_KRR_CORRECTION = None
_GPU_KRR_CORRECTION = None


def _cpu_krr_correction():
    """
    ``krr_correction`` of ``kernels/krr.cu`` as a parallel Numba loop over queries (compiled on first
    use, cached on disk): the same whitening, distances, kernels and sums in the same order.
    """
    global _CPU_KRR_CORRECTION
    if _CPU_KRR_CORRECTION is None:
        import math

        import numba as nb

        s3, s5 = math.sqrt(3.0), math.sqrt(5.0)

        @nb.njit(parallel=True, cache=True)
        def correction(X, leaf, W, C, alpha, rank, kid, out):  # pragma: no cover - compiled
            n, d = X.shape
            fd = alpha.shape[2]
            for i in nb.prange(n):
                k = leaf[i]
                z = np.empty(d)
                for a in range(d):
                    s = 0.0
                    for c in range(d):
                        s += W[k, a, c] * X[i, c]
                    z[a] = s
                for f in range(fd):
                    out[i, f] = 0.0
                for j in range(rank[k]):
                    q = 0.0
                    for c in range(d):
                        t = z[c] - C[k, j, c]
                        q += t * t
                    if kid == 0:
                        phi = math.exp(-0.5 * q)
                    elif kid == 1:
                        r = s3 * math.sqrt(q)
                        phi = (1.0 + r) * math.exp(-r)
                    else:
                        r = s5 * math.sqrt(q)
                        phi = (1.0 + r + (5.0 / 3.0) * q) * math.exp(-r)
                    for f in range(fd):
                        out[i, f] += phi * alpha[k, j, f]

        _CPU_KRR_CORRECTION = correction
    return _CPU_KRR_CORRECTION


def _gpu_krr_correction():
    """``krr_correction`` of ``kernels/krr.cu`` (compiled on first use)."""
    global _GPU_KRR_CORRECTION
    if _GPU_KRR_CORRECTION is None:
        from src import kernels

        _GPU_KRR_CORRECTION = kernels.module("krr").get_function("krr_correction")
    return _GPU_KRR_CORRECTION


# How KRREnrichedModel combines the kernel with the base model's polynomial: both fitted together
# ("krr-poly"), the kernel fitted to the polynomial's residuals ("sequential"), or the kernel alone
# fitted to the values ("kernel_only").
KRR_ENRICHING = ("krr-poly", "sequential", "kernel_only")
_KRR_CHUNK_ELEMENTS = 1 << 24  # bound on one finalize chunk's (rows x centres) Nystrom factor, and on a K block
# lambda = mu_max(K) / _KRR_CONDITION_TARGET bounds the condition number of the solved system; the target is
# to be derived from the floating-point format (the fit is float64).
_KRR_CONDITION_TARGET = 1e12
# The pivoted Cholesky stops once trace(K - Psi Psi^T) <= _KRR_TRACE_FACTOR lambda. The trace bounds the
# operator norm, so then ||K - Psi Psi^T|| / lambda <= _KRR_TRACE_FACTOR, and the Nystrom fit's residual at
# the leaf's points is within a factor 1 + _KRR_TRACE_FACTOR of the residual of KRR with the full K (also
# with the polynomial of krr-poly, whose system is KRR with K projected off the polynomials).
_KRR_TRACE_FACTOR = 10.0
# Power iterations for mu_max(K) from the ones vector: K's entries are positive, so its leading
# eigenvector is too, and the ones vector lies close to it (2 iterations reach about 1e-5).
_KRR_POWER_ITERATIONS = 4


def _segment_max_columns(vals: Array, starts: Array) -> Array:
    """(K, f) per-block maxima of every column of ``vals`` (N, f); ``reduce_max_1d`` takes one column."""
    return xp.stack([reduce_max_1d(xp.ascontiguousarray(vals[:, j]), starts) for j in range(vals.shape[1])], axis=1)


def _squared_distances(Z: Array, C: Array) -> Array:
    """
    ``|Z - C|^2`` with ``Z`` (..., d) against centres ``C`` (..., p, d), shape (..., p), summed
    coordinate by coordinate in a fixed order, so a value's bits depend on its two points only.
    """
    q = None
    for j in range(C.shape[-1]):
        diff = Z[..., None, j] - C[..., j]
        q = diff * diff if q is None else q + diff * diff
    return q


def _kernel_mu_max(Z: Array, starts: Array, counts: Array, kern) -> Array:
    """
    The largest eigenvalue of every leaf's kernel matrix ``K`` (between its rows of ``Z``), by
    ``_KRR_POWER_ITERATIONS`` power iterations from the ones vector, an underestimate. ``K`` is built for
    a few leaves of one size at a time (``count_groups``, at most ``_KRR_CHUNK_ELEMENTS`` entries), so no
    padding enters a sum and a leaf's bits do not depend on the other leaves of the batch.
    """
    def dot(a, b):
        return det_einsum("nab,nb->na", xp.ascontiguousarray(a[:, None, :]), xp.ascontiguousarray(b))[:, 0]

    mu = xp.zeros(starts.shape[0])
    for ids, rows in count_groups(counts, starts):
        c = int(rows.shape[1])
        step = max(1, _KRR_CHUNK_ELEMENTS // (c * c))
        for s in range(0, int(ids.shape[0]), step):
            Zb = Z[rows[s:s + step]]  # (b, c, d)
            Kb = kern(_squared_distances(Zb, Zb[:, None, :, :]))  # (b, c, c)
            u = xp.ones(Zb.shape[:2])
            for _ in range(_KRR_POWER_ITERATIONS):
                u = det_einsum("nab,nb->na", Kb, u)
                u = u / xp.sqrt(dot(u, u))[:, None]
            mu[ids[s:s + step]] = dot(u, det_einsum("nab,nb->na", Kb, u)) / dot(u, u)
    return mu


def _segment_argmax(vals: Array, labels: Array, starts: Array) -> Array:
    """(K,) row of each block's largest value, the lowest row on a tie (exact: the maximum is one of the values)."""
    best = reduce_max_1d(vals, starts)
    neg_pos = -(xp.arange(vals.shape[0]) - starts[labels]).astype(xp.float64)
    return starts - reduce_max_1d(xp.where(vals == best[labels], neg_pos, -xp.inf), starts).astype(xp.int64)


def _pivoted_cholesky(Z: Array, first: Array, labels: Array, starts: Array, kern, tol: Array, caps: Array,
                      p: int) -> tuple[Array, Array, Array]:  # fmt: skip
    """
    Greedy pivoted partial Cholesky of every leaf's kernel matrix ``K`` (between the leaf's rows of
    ``Z``, the whitened points), batched over the leaves, without forming ``K``: ``(Psi, pivots,
    rank)``, with ``Psi`` (n, p) such that ``Psi Psi^T`` is the Nystrom approximation of ``K`` from
    the pivots' columns, ``pivots`` (K, p) rows and ``rank`` (K,). Columns of ``Psi`` past a leaf's
    rank are zero on its rows, and pivots past it are the leaf's first row.

    The first pivot is ``first`` (K,); each later one is the leaf's row of largest residual variance
    ``diag(K - Psi Psi^T)``, the lowest on a tie. That is column-pivoted QR of ``K^1/2``, and it
    spreads the pivots over the leaf: each is the point the pivots so far explain least. A leaf stops
    once its residual trace ``trace(K - Psi Psi^T)`` is at most ``tol`` (K,) or its rank reaches
    ``caps`` (K,); each pivot's residual variance was then at least the mean, so the pivots' kernel
    matrix ``L L^T`` (``L = Psi[pivots]``) has ``L_jj^2 > tol / n``. Every reduction
    is per leaf, so a leaf's pivots and bits do not depend on the other leaves of the batch. Assumes
    ``k(0) = 1``, as every kernel of ``KRR_KERNELS`` has.
    """
    n, K = Z.shape[0], starts.shape[0]
    resid = xp.ones(n)  # diag(K - Psi Psi^T)
    Psi = xp.zeros((n, p))
    pivots = xp.repeat(starts[:, None], p, axis=1)
    rank = xp.zeros(K, dtype=xp.int64)
    for j in range(p):
        piv = first if j == 0 else _segment_argmax(resid, labels, starts)
        active = (rank < caps) & (reduce_sum_1d(resid, starts) > tol)
        if not bool(xp.any(active)):
            break
        col = kern(_squared_distances(Z, Z[piv][labels][:, None, :])[:, 0])  # K[:, pivot]
        if j:
            col = col - det_einsum("nab,nb->na", xp.ascontiguousarray(Psi[:, None, :j]),
                                   xp.ascontiguousarray(Psi[piv[labels], :j]))[:, 0]  # fmt: skip
        scale = xp.where(active, 1.0 / xp.sqrt(xp.where(active, resid[piv], 1.0)), 0.0)
        Psi[:, j] = col * scale[labels]
        resid = xp.maximum(resid - Psi[:, j] ** 2, 0.0)
        resid[piv[active]] = 0.0  # the pivot is explained exactly, up to round-off; never chosen again
        pivots[:, j] = xp.where(active, piv, starts)
        rank = rank + active
    return Psi, pivots, rank


@LOCAL_MODELS.register
class KRREnrichedModel(LocalModel):
    """
    A base model (``fit``, the acceptance test and the splits unchanged) enriched on every deployed
    leaf by restricted (Nystrom, or subset-of-regressors) kernel ridge regression:
    ``f_hat(x) = f_base(x) + sum_j alpha_j k(q(x, z_j))``, with ``q = (x - z)^T T (x - z)`` the
    squared distance in the leaf's trust metric. ``T`` is the kernel's length scale, so there is no
    length-scale setting: it sets the kernel's orientation and its per-leaf scale, at which the leaf's
    farthest point from its centroid is at distance 1 (between two points of the leaf ``q <= 4``).

    ``finalize`` fits every leaf on its ``n`` points. The centres ``z_j`` are the pivots of a greedy
    pivoted partial Cholesky of the leaf's kernel matrix ``K`` (``_pivoted_cholesky``): the first is
    the point nearest the centroid, each next the point the centres so far explain least, which
    spreads them over the leaf. The ridge is the leaf's own, ``lambda = mu_max(K) / _KRR_CONDITION_TARGET``
    (``krr_lambda``), so the solved system's condition number is at most the target: ``mu_max(K)`` comes
    first, by power iteration on ``K`` itself (``_kernel_mu_max``). The leaf then adds centres until the
    Nystrom error's trace ``trace(K - Psi Psi^T)``, which bounds its operator norm, is at most
    ``_KRR_TRACE_FACTOR lambda``, or until ``p_max = floor(max_center_fraction m)`` centres (or its ``n``
    points); ``krr_rank`` is the number it uses. Below the trace bound, the fit's residual at the leaf's
    points is within a factor ``1 + _KRR_TRACE_FACTOR`` of that of KRR with the full ``K``; a leaf stopped
    by the cap has no such guarantee, but no centre count makes a fit worse than the base model's, since
    ``alpha = 0`` is always feasible.

    With ``Psi`` (n, p) the Nystrom factor and ``L = Psi[pivots]`` lower triangular,
    ``K_zz = L L^T`` and ``Phi = Psi L^T`` (``Phi`` the kernel between the points and the centres), so
    the restricted KRR system ``(Phi^T Phi + lambda K_zz) alpha = Phi^T r`` is
    ``(Psi^T Psi + lambda I) beta = Psi^T r`` with ``alpha = L^-T beta``, and the model at the leaf's
    points is ``Psi beta``. That system is better conditioned than the one in ``alpha``: it holds no
    ``K_zz``, and its pivots satisfy ``L_jj^2 > _KRR_TRACE_FACTOR lambda / n``.

    ``krr_enriching`` says what the kernel fits; ``TrainingConfig`` picks the plan's default when it is
    ``None`` (``"krr-poly"`` for ART, ``"sequential"`` for AFINNI, whose leaves also predict outside
    their trust regions, where the jointly fitted polynomial extrapolates poorly):

    - ``"krr-poly"`` (the KRR-poly model of Ghosh et al., arXiv:2308.07418): the base
      model's polynomial and the kernel together, minimizing
      ``|Phi alpha + P mu - y|^2 + lambda alpha^T K_zz alpha`` over both, with ``P`` the base model's
      basis at the points and ``y`` the values. Eliminating ``mu`` replaces ``Psi`` by its part
      orthogonal to the basis, ``Psi_Q = Psi - P P^+ Psi``:
      ``(Psi_Q^T Psi_Q + lambda I) beta = Psi_Q^T r``, then ``mu = P^+ (y - Psi beta)``. Both
      projections are the base model's own ``fit`` (of the columns of ``Psi``, and of
      ``y - Psi beta``), so ``mu`` replaces the base model's columns in its own coordinates and a leaf
      still predicts base model plus correction. It needs a base model with ``linear_least_squares``
      (``affine_lsq``, ``quadratic_lsq``); with any other the constructor raises, so the choice of a
      different base model is never silent.
    - ``"sequential"``: the kernel fitted to the base model's residuals ``r``, the first step of
      alternating between the two.
    - ``"kernel_only"``: the kernel fitted to the values, and a deployed leaf's output is the KRR model
      alone, ``f_hat(x) = sum_j alpha_j k(q(x, z_j))``.

    The acceptance test and the splits use the base fit alone, so the tree is always the base model's.
    ``alpha = 0`` is feasible, so the squared error over the leaf's points cannot grow, but a single
    point's can (a leaf across a discontinuity rings). With ``fallback`` (the default), an output whose
    largest error at the leaf's points grows keeps the base model alone (``alpha = 0`` for it, and for
    ``"krr-poly"`` the base fit's columns on a leaf with no active output), so no deployed leaf is
    worse at its own points than its base model; the leaf is therefore not re-tested and split
    (``retest_after_finalize``).

    ``m`` is the points every leaf holds: ``TrainingConfig`` sets ``points_per_leaf`` from
    ``min_pts_per_cluster`` (AFINNI) or ``points_per_feature`` from ``art.sample_multiplier`` (ART,
    ``m = ceil(points_per_feature x n_features(d))``).

    Columns besides the base model's: ``krr_whiten`` (d, d), ``W`` with ``W^T W = T``, so that
    ``q(x, y) = |W x - W y|^2``; ``krr_centers`` (p_max, d), the centres as ``W z_j``; ``krr_alpha``
    (p_max, fd); ``krr_lambda``, the leaf's ridge; ``krr_rank``, the centres the leaf uses (its first ``krr_rank`` slots; the rest hold
    zeros and are never read); per output, the largest absolute error over the leaf's points of the
    base model and of the deployed model, ``krr_max_abs_before`` and ``krr_max_abs_after`` (fd), and
    ``krr_active`` (fd), whether the KRR model is used. A system that is not positive definite keeps
    ``alpha = 0`` (the base model alone, inactive).
    """

    name = "krr_enriched"
    needs_trust_matrix = True
    retest_after_finalize = False

    def __init__(self, base: ComponentSpec = None, max_center_fraction: float = 0.2, points_per_leaf: int | None = None,
                 points_per_feature: float | None = None, kernel: str = "gaussian",
                 fallback: bool = True, krr_enriching: str | None = None):  # fmt: skip
        if isinstance(base, list):  # a (name, settings) pair read back from JSON
            base = tuple(base)
        self.base_spec = base
        self.base = AffineLSQModel() if base is None else LOCAL_MODELS.create(base)
        if isinstance(self.base, KRREnrichedModel):
            raise ValueError("KRREnrichedModel needs a base model that is not itself KRR-enriched.")
        if kernel not in KRR_KERNELS:
            raise ValueError(f"Unknown KRR kernel {kernel!r}; choose one of {sorted(KRR_KERNELS)}.")
        if not 0 < max_center_fraction <= 1:
            raise ValueError(f"max_center_fraction must be in (0, 1]; got {max_center_fraction!r}.")
        if points_per_leaf is not None and int(points_per_leaf) < 1:
            raise ValueError(f"points_per_leaf must be >= 1; got {points_per_leaf!r}.")
        if krr_enriching is not None and krr_enriching not in KRR_ENRICHING:
            raise ValueError(f"krr_enriching must be one of {KRR_ENRICHING}; got {krr_enriching!r}.")
        if krr_enriching == "krr-poly" and not self.base.linear_least_squares:
            raise ValueError(f"krr_enriching='krr-poly' (ART's default) needs a least-squares base model (affine_lsq, "
                             f"quadratic_lsq); got {self.base.name!r}. Choose one, or krr_enriching='sequential'.")  # fmt: skip
        self.max_center_fraction, self.kernel = float(max_center_fraction), kernel
        self.fallback, self.krr_enriching = bool(fallback), krr_enriching
        self.points_per_leaf = None if points_per_leaf is None else int(points_per_leaf)
        self.points_per_feature = None if points_per_feature is None else float(points_per_feature)
        # The base model's data needs and ART feature space are the enriched model's.
        self.needs_centroid_value = self.base.needs_centroid_value
        self.needs_centroid_grad = self.base.needs_centroid_grad
        self.needs_point_grad = self.base.needs_point_grad
        self.centred_features = self.base.centred_features

    def settings(self):
        return {"base": (self.base.name, self.base.settings()), "max_center_fraction": self.max_center_fraction,
                "points_per_leaf": self.points_per_leaf, "points_per_feature": self.points_per_feature,
                "kernel": self.kernel, "fallback": self.fallback,
                "krr_enriching": self.krr_enriching}  # fmt: skip

    def max_centers(self, d: int) -> int:
        """``p_max``, the most centres a leaf may use and the width of its centre columns (see the class docstring)."""
        if self.points_per_leaf is not None:
            m = self.points_per_leaf
        elif self.points_per_feature is not None:
            m = int(np.ceil(self.points_per_feature * self.base.n_features(d)))
        else:
            raise ValueError("KRREnrichedModel needs points_per_leaf or points_per_feature; TrainingConfig sets one.")
        return max(1, int(self.max_center_fraction * m + 1e-9))

    def n_features(self, d):
        return self.base.n_features(d)

    def features(self, Z):
        return self.base.features(Z)

    def columns(self, d, fd):
        p = self.max_centers(d)
        return {**self.base.columns(d, fd), "krr_whiten": ParamSpec((d, d)), "krr_centers": ParamSpec((p, d)),
                "krr_alpha": ParamSpec((p, fd)), "krr_rank": ParamSpec((), np.int64), "krr_lambda": ParamSpec(()),
                "krr_max_abs_before": ParamSpec((fd,)), "krr_max_abs_after": ParamSpec((fd,)),
                "krr_active": ParamSpec((fd,), np.bool_)}  # fmt: skip

    def fit(self, data):
        return self.base.fit(data)

    def finalize(self, data, params):
        if data.trust_matrix is None:
            raise RuntimeError("KRREnrichedModel.finalize needs the leaves' trust matrices.")
        if self.krr_enriching is None:
            raise ValueError("KRREnrichedModel needs krr_enriching; TrainingConfig sets the plan's default.")
        base_final = self.base.finalize(data, params)
        K, d, fd = int(data.counts.shape[0]), data.X.shape[1], data.F.shape[1]
        p = self.max_centers(d)
        base_params = {**params, **base_final, "centroids": data.centroids, "f": data.f_c}
        R = data.F - self.base.evaluate(base_params, data.X, data.labels)  # (N, fd) the base model's residuals
        # W = Lambda^1/2 V^T from T = V Lambda V^T, so (x - y)^T T (x - y) = |W x - W y|^2.
        lam, V = xp.linalg.eigh(data.trust_matrix)
        W = xp.sqrt(xp.maximum(lam, 0.0))[:, :, None] * xp.swapaxes(V, 1, 2)
        out = {"krr_whiten": W, "krr_centers": xp.zeros((K, p, d)), "krr_alpha": xp.zeros((K, p, fd)),
               "krr_rank": xp.zeros(K, dtype=xp.int64), "krr_lambda": xp.zeros(K), "krr_active": xp.zeros((K, fd), dtype=bool),
               "krr_max_abs_before": xp.empty((K, fd)), "krr_max_abs_after": xp.empty((K, fd))}  # fmt: skip
        if self.krr_enriching == "krr-poly":  # the jointly fitted polynomial replaces the base fit's columns
            out.update({k: xp.empty_like(params[k]) for k in self.base.columns(d, fd)})
        # Chunks of whole leaves, so the (rows, p) Nystrom factor stays bounded; a leaf's values do
        # not depend on the chunk it falls in.
        ends = np.cumsum(np.asarray(to_host(data.counts), dtype=np.int64))
        rows_per_chunk = max(1, _KRR_CHUNK_ELEMENTS // max(1, p))
        a = 0
        while a < K:
            first = int(ends[a - 1]) if a else 0
            b = max(a + 1, int(np.searchsorted(ends, first + rows_per_chunk, side="right")))
            self._fit_chunk(data, params, R, W, a, b, first, int(ends[b - 1]), out)
            a = b
        return {**base_final, **out}

    def _fit_chunk(self, data, params, R, W, a, b, lo, hi, out) -> None:
        """
        Fit leaves ``a:b`` (rows ``lo:hi``) into ``out``; ``R`` holds the base model's residuals and
        ``params`` its fitted columns.
        """
        kern = KRR_KERNELS[self.kernel]
        counts, starts = data.counts[a:b], data.starts[a:b] - lo
        labels = data.labels[lo:hi] - a
        X, F, centroids = data.X[lo:hi], data.F[lo:hi], data.centroids[a:b]
        p = out["krr_alpha"].shape[1]
        Z = det_einsum("nab,nb->na", W[a:b][labels], X)  # whitened points (n, d)
        Zc = det_einsum("nab,nb->na", W[a:b], centroids)  # whitened centroids (k, d)
        first = _segment_argmax(-_squared_distances(Z, Zc[labels][:, None, :])[:, 0], labels, starts)
        lam = _kernel_mu_max(Z, starts, counts, kern) / _KRR_CONDITION_TARGET
        Psi, pivots, rank = _pivoted_cholesky(Z, first, labels, starts, kern, _KRR_TRACE_FACTOR * lam, xp.minimum(counts, p), p)
        used = xp.arange(p)[None, :] < rank[:, None]  # (k, p)
        # L = Psi[pivots], lower triangular in exact arithmetic; a padded slot's row is the identity's,
        # so its alpha equals its beta, which is zero (its column of Psi is).
        L = xp.where(used[:, :, None] & xp.tri(p, dtype=bool), Psi[pivots], 0.0) + xp.eye(p) * (~used)[:, :, None]
        Rc = R[lo:hi]

        def base_fit(values):
            """The base model fitted to ``values`` (n, f) on these leaves, and its prediction at their points."""
            fitted = self.base.fit(ClusterFitData(X=X, F=values, G=None, labels=labels, starts=starts, counts=counts,
                                                  centroids=centroids, f_c=None, g_c=None))  # fmt: skip
            return fitted, self.base.evaluate({**fitted, "centroids": centroids}, X, labels)

        def kernel_part(beta):
            """The KRR model at the leaves' points, ``Phi alpha = Psi beta`` (n, fd)."""
            return det_einsum("np,npf->nf", Psi, beta[labels])

        # The features and what they fit. krr-poly: the part of Psi the base basis cannot represent,
        # against the residuals (equal to it against the values, since Psi_Q^T P = 0, and smaller numbers).
        Psi_fit = Psi - base_fit(Psi)[1] if self.krr_enriching == "krr-poly" else Psi
        Y = F if self.krr_enriching == "kernel_only" else Rc
        if IS_CUPY_BACKEND:  # reproducible, batch-independent sums
            G = segment_cross(Psi_fit, Psi_fit, starts, counts, symmetric=True)
            B = segment_cross(Psi_fit, Y, starts, counts)
        else:
            groups = count_groups(counts, starts)
            P_g = [Psi_fit[rows] for _, rows in groups]
            G = grouped_cross(groups, P_g, P_g)
            B = grouped_cross(groups, P_g, [Y[rows] for _, rows in groups])
        # A rank-0 leaf's system is the identity, so it stays finite; such a leaf is never active.
        beta = spd_solve(G + xp.where(rank > 0, lam, 1.0)[:, None, None] * xp.eye(p), B)  # (k, p, fd)
        # alpha = L^-T beta by back substitution, one slot at a time, so every sum keeps its order.
        alpha = xp.zeros_like(beta)
        for j in range(p - 1, -1, -1):
            s = beta[:, j]
            if j < p - 1:
                s = s - det_einsum("np,npf->nf", xp.ascontiguousarray(L[:, j + 1:, j]), xp.ascontiguousarray(alpha[:, j + 1:]))
            alpha[:, j] = s / L[:, j, j][:, None]
        solved = xp.all(xp.isfinite(beta), axis=(1, 2)) & xp.all(xp.isfinite(alpha), axis=(1, 2)) & (rank > 0)
        beta = xp.where(solved[:, None, None], beta, 0.0)
        alpha = xp.where(solved[:, None, None], alpha, 0.0)
        before = _segment_max_columns(xp.abs(Rc), starts)  # the base model's
        if self.krr_enriching == "krr-poly":
            poly, P_mu = base_fit(F - kernel_part(beta))
            after = _segment_max_columns(xp.abs(F - P_mu - kernel_part(beta)), starts)
        else:
            after = _segment_max_columns(xp.abs(Y - kernel_part(beta)), starts)
        active = solved[:, None] & xp.ones_like(before, dtype=bool)
        if self.fallback:
            # An output whose largest error at the leaf's points grows keeps the base model alone.
            active = active & (after <= before)
            if self.krr_enriching == "krr-poly" and not bool(xp.all(active | ~solved[:, None])):
                # mu depends on alpha, so refit it without the dropped outputs' alpha; fitting is
                # output by output, so the kept outputs' mu do not change.
                poly = base_fit(F - kernel_part(xp.where(active[:, None, :], beta, 0.0)))[0]
            alpha = xp.where(active[:, None, :], alpha, 0.0)
            after = xp.where(active, after, before)
        if self.krr_enriching == "krr-poly":
            # A leaf with no active output keeps the base fit's own columns, bit for bit.
            keep = xp.any(active, axis=1)
            for k, v in poly.items():
                out[k][a:b] = xp.where(keep.reshape((-1,) + (1,) * (v.ndim - 1)), v, params[k][a:b])
        out["krr_centers"][a:b] = xp.where(used[:, :, None], Z[pivots], 0.0)
        out["krr_alpha"][a:b] = alpha
        out["krr_rank"][a:b] = rank
        out["krr_lambda"][a:b] = lam
        out["krr_active"][a:b] = active
        out["krr_max_abs_before"][a:b] = before
        out["krr_max_abs_after"][a:b] = after

    def correction(self, params: dict[str, Array], X: Array, cluster_ids: Array) -> Array:
        """
        ``sum_j alpha_j k(q(x, z_j))`` of leaf ``cluster_ids[i]`` at ``X[i]``, (N, fd) for (N,) ids:
        one compiled thread per query (``_cpu_krr_correction``, ``kernels/krr.cu``), which reads its
        leaf's parameters in place instead of gathering (N, p, d) copies of them.
        """
        X = xp.ascontiguousarray(xp.asarray(X, dtype=xp.float64))
        ids = xp.ascontiguousarray(xp.asarray(cluster_ids, dtype=xp.int64))
        W, C, alpha = (xp.ascontiguousarray(params[k], dtype=xp.float64) for k in ("krr_whiten", "krr_centers", "krr_alpha"))
        rank = xp.ascontiguousarray(params["krr_rank"], dtype=xp.int64)
        (n, d), (p, fd) = X.shape, alpha.shape[1:]
        out = xp.empty((n, fd))
        if n == 0:
            return out
        kid = KRR_KERNEL_IDS[self.kernel]
        if IS_CUPY_BACKEND:
            Z = xp.empty((n, d))  # each thread's whitened query
            _gpu_krr_correction()(((n + 127) // 128,), (128,), (X, ids, W, C, alpha, rank, Z, out, np.int64(n), np.int32(d),
                                                                np.int32(p), np.int32(fd), np.int32(kid)))  # fmt: skip
        else:
            _cpu_krr_correction()(X, ids, W, C, alpha, rank, kid, out)
        return out

    def evaluate(self, params, X, cluster_ids):
        """
        The base model, plus the correction once ``finalize`` has fitted it (not in the acceptance
        test; with ``krr_enriching="krr-poly"`` the base model's columns are the jointly fitted ones);
        with ``"kernel_only"``, the KRR model alone on every active output.
        """
        out = self.base.evaluate(params, X, cluster_ids)
        if "krr_alpha" not in params:
            return out
        if cluster_ids.ndim == 1:
            krr = self.correction(params, X, cluster_ids)
        else:  # (n, k) candidates: one column at a time, so no (n, k, p, d) gather is formed.
            krr = xp.stack([self.correction(params, X, cluster_ids[:, j]) for j in range(cluster_ids.shape[1])], axis=1)
        if self.krr_enriching != "kernel_only":
            return out + krr  # an inactive output has alpha = 0
        return xp.where(params["krr_active"][cluster_ids], krr, out)


_TAYLOR_MODES = (
    SurrogateMode.TAYLOR_LSQ_HESS,
    SurrogateMode.TAYLOR_COV_HESS,
    SurrogateMode.TAYLOR_COV_NO_HESS,
    SurrogateMode.TAYLOR_EXACT_HESS,
)
_AFFINE_MODES = (
    SurrogateMode.AFFINE_COV_HESS,
    SurrogateMode.AFFINE_COV_NO_HESS,
    SurrogateMode.AFFINE_EXACT_HESS,
    SurrogateMode.AFFINE_COV_HESS_EXACT_GRAD,
)


def local_model_for_mode(mode: SurrogateMode, second_order: bool = False) -> LocalModel:
    """The local model a ``SurrogateMode`` uses (``second_order`` only affects Taylor)."""
    if mode == SurrogateMode.NEAREST_NEIGHBOR:
        return ConstantModel()
    if mode in _TAYLOR_MODES:
        return TaylorModel(second_order=second_order)
    if mode in _AFFINE_MODES:
        return AffineLSQModel()
    raise ValueError(f"No local model for mode {mode}")


def make_local_model(config) -> LocalModel:
    """The local model ``config`` uses (``config.components().local_model``)."""
    return config.components().local_model


# Columns every accepted cluster stores, whatever its model: "trust_matrix" is the trust-region matrix
# (T in the companion), "E_cluster_abs" / "E_cluster_rel" the errors e_a / e_r.
SHARED_COLUMNS = ("centroids", "f", "trust_matrix", "E_cluster_abs", "E_cluster_rel", "counts")


def output_columns(model: LocalModel, d: int, fd: int) -> dict[str, ParamSpec]:
    """Every column stored per accepted cluster: the shared ones plus the model's."""
    own = model.columns(d, fd)
    clash = sorted(set(own) & set(SHARED_COLUMNS))
    if clash:
        raise ValueError(
            f"Local model {model.name!r} declares reserved column name(s) {clash}; "
            f"{list(SHARED_COLUMNS)} are stored for every model."
        )
    return {
        "centroids": ParamSpec((d,)),
        "f": ParamSpec((fd,)),
        "trust_matrix": ParamSpec((d, d)),
        # The acceptance criterion's errors per output component (see src.components.acceptance).
        "E_cluster_abs": ParamSpec((fd,)),
        "E_cluster_rel": ParamSpec((fd,)),
        "counts": ParamSpec((), np.int64),
        **own,
    }


@dataclass
class DeployedLeaves:
    """Leaf rows for a ``ColumnBuffer`` (shared columns plus the model's) and which clusters they are."""

    idx: Array  # (L,) positions in the batch of the clusters kept as leaves
    rows: dict[str, Array]  # every column of output_columns, one row per kept cluster
    failed: Array  # positions that failed the re-test of the finalized model


def deploy_leaves(
    model: LocalModel,
    trust_region,
    acceptance,
    data: ClusterFitData,
    idx: Array,
    params: dict[str, Array],
    E_abs: Array,
    E_rel: Array,
    retest: bool = True,
    store_trust_matrix: bool = True,
) -> DeployedLeaves:
    """
    Turn clusters ``idx`` of a fitted batch into deployed leaves: their ``trust_matrix``, the model's
    accepted-only columns (``finalize``) and, when finalize adds columns, ``retest`` and the model's
    ``retest_after_finalize``, a re-test of the model that will actually be deployed; clusters it fails are
    returned in ``failed`` (the caller splits them) instead of becoming leaves. Without
    ``retest`` (ART fallback leaves) every cluster is kept with its fit errors.
    Without ``store_trust_matrix`` (routed-only ART models) no ``"trust_matrix"`` is returned (nor
    computed, unless the model needs it in ``finalize``).
    Both algorithm plans call this, in AFINNI's order: preliminary acceptance first,
    then this.
    """
    idx_mask = xp.zeros(len(data.counts), dtype=bool)
    idx_mask[idx] = True
    point_mask = idx_mask[data.labels]
    X = data.X[point_mask]
    G = data.G[point_mask] if data.G is not None else None
    F = data.F[point_mask]
    counts = data.counts[idx]
    labels = repeats(xp.arange(int(idx.shape[0])), counts)
    starts = xp.r_[0, xp.cumsum(counts)[:-1]]
    own = {k: v[idx] for k, v in params.items()}
    centroids, f_c = data.centroids[idx], data.f_c[idx]

    # Trust matrix of each leaf, used by the trust-region test at inference (and by a model that needs it).
    need_trust = store_trust_matrix or model.needs_trust_matrix
    trust_matrices = trust_region.shapes(X, centroids, labels, counts) if need_trust else None
    # Parameters the model only computes for leaves (e.g. the second-order Taylor term).
    final = model.finalize(
        ClusterFitData(
            X=X, F=F, G=G, labels=labels, starts=starts, counts=counts, centroids=centroids,
            f_c=f_c, g_c=data.g_c[idx] if data.g_c is not None else None, trust_matrix=trust_matrices,
        ),
        own,
    )  # fmt: skip
    E_abs, E_rel = E_abs[idx], E_rel[idx]
    failed = idx[:0]
    if final and retest and model.retest_after_finalize:
        # Accepted-only columns change predictions, so re-test the deployed model.
        F_final = model.evaluate({**own, **final, "centroids": centroids, "f": f_c}, X, labels)
        still, E_abs, E_rel = acceptance(F, F_final, starts, counts)
        if not bool(xp.all(still)):
            keep = xp.nonzero(still)[0]
            failed = idx[~still]
            idx, counts, E_abs, E_rel = idx[keep], counts[keep], E_abs[keep], E_rel[keep]
            trust_matrices = trust_matrices[keep] if trust_matrices is not None else None
            centroids, f_c = centroids[keep], f_c[keep]
            own = {k: v[keep] for k, v in own.items()}
            final = {k: v[keep] for k, v in final.items()}
    rows = {
        "centroids": centroids,
        "f": f_c,
        **({"trust_matrix": trust_matrices} if store_trust_matrix else {}),  # computed for the model only otherwise
        "E_cluster_abs": E_abs,
        "E_cluster_rel": E_rel,
        "counts": counts.astype(xp.int64),
        **own,
        **final,
    }
    return DeployedLeaves(idx, rows, failed)
