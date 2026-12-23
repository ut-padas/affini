"""
Per-node split search arithmetic: the batched rows, the bins search's cut sums, hard SSE and the
soft search's objective and step.

The arrays keep the short names of the formulas and of the kernels in
``src/kernels/art_split_search.cu``: ``w`` (K, d) is each node's plane normal and ``z`` (K,)
its offset (the plane ``(a, z)`` of the companion), ``T`` (K,) the soft gate's width (``h``),
``delta`` the weight floor, ``lam`` the fixed ridge (``lambda``; 0 unless
``ARTSettings.leaf_fit="tikhonov"``), ``beta`` the children's
coefficients (``B_-1``, ``B_1``), and ``WL``, ``WR`` the soft weights of the left and right
child (``W_-1``, ``W_1``).
"""
import copy
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from src import IS_CUPY_BACKEND, Array, kernels, to_host, xp
from src.art.geometry import plane_scores
from src.numerics import (
    count_groups,
    det_einsum,
    grouped_cross,
    reduce_sum_1d,
    segment_cross,
    segment_layout,
    spd_factor,
    spd_solve,
    spd_solve_factored,
)


@dataclass
class SplitRows:
    """
    The rows of the nodes being split, with their affine split features (training views
    only). No per-point outer product is ever formed, which would cost ``N p^2`` memory
    traffic per Gram and dominate at high dimension, and a node's arithmetic never depends
    on the other nodes of its batch. NumPy: batched matrix products over the nodes grouped
    by point count (no padding). CuPy: ``segment_cross`` over each node's contiguous rows,
    reproducible between runs, where cuBLAS-batched products pick algorithms (and so
    rounding) by batch count.
    """

    U: Array  # (N, d) normalized points u
    Y: Array  # (N, fd) outputs scaled by each node's tolerance scale (y_i in the companion)
    Phi: Array  # (N, p) the leaf model's split features (phi_i: [u, 1] for affine leaves)
    labels: Array  # (N,)
    counts: Array  # (K,) points per node
    ridge: float = 1e-8  # lambda as a fraction of each node's mean Gram diagonal; 0: no ridge (ARTSettings.leaf_fit)
    # (K, d) when set: the fits of a plane w also see the plane feature (((u - center)^T w) / scale)^2 (``at_plane``)
    center: Array | None = None
    # (K, d, d) with spread^T spread the node's covariance, so |spread w| is its standard deviation along w;
    # None: the points are whitened (covariance I) and a unit w has standard deviation 1
    spread: Array | None = None
    scale: Array | None = None  # (K,) the plane feature's length, when fixed (the soft search's start plane)
    starts: Array = field(init=False)
    lam: Array = field(init=False)  # (K,) fixed ridge per node (lambda in the companion)
    groups: list = field(init=False)  # NumPy: (node ids (g,), row ids (g, c)) per distinct count c

    def __post_init__(self) -> None:
        self._index_nodes()
        tr = segment_sum(xp.sum(self.Phi**2, axis=1), self.starts)
        self.lam = self.ridge * tr / self.Phi.shape[1] + (1e-300 if self.ridge > 0 else 0.0)

    def _index_nodes(self) -> None:
        """Derive the node layout from ``counts`` and gather the feature and output blocks of the CPU sums."""
        self.starts = xp.r_[0, xp.cumsum(self.counts)[:-1]]
        self.groups = [] if IS_CUPY_BACKEND else count_groups(self.counts, self.starts)
        self._blocks = {id(a): [a[rows] for _, rows in self.groups] for a in (self.Phi, self.Y) if a is not None}
        if IS_CUPY_BACKEND:  # the kernels index with int64 labels; the chunk layout is shared by every sum
            self.labels = self.labels.astype(xp.int64, copy=False)
            self._layout = segment_layout(self.starts, self.counts)

    def subset(self, nodes: Array, *, fits: bool = True) -> tuple["SplitRows", Array]:
        """
        The rows of ``nodes`` (increasing positions) alone, and those rows' positions here. Every sum
        and solve is per node, over the same rows in the same order, so each node's results keep
        their bits; ``lam`` is copied rather than recomputed. ``fits=False`` leaves out the
        features and outputs, for ``frozen_loss``, which only moves the gates.
        """
        kept = xp.zeros(int(self.counts.shape[0]), dtype=bool)
        kept[nodes] = True
        at = xp.nonzero(kept[self.labels])[0]
        out = copy.copy(self)
        out.U = self.U[at]
        out.Y, out.Phi = (self.Y[at], self.Phi[at]) if fits else (None, None)
        out.labels = (xp.cumsum(kept) - 1)[self.labels[at]]
        out.counts, out.lam = self.counts[nodes], self.lam[nodes]
        out.center, out.spread, out.scale = (None if a is None else a[nodes] for a in (self.center, self.spread, self.scale))
        out._index_nodes()
        return out, at

    def at_plane(self, w: Array) -> tuple["SplitRows", Array, Array]:
        """
        These rows with the plane feature of ``w`` (K, d) appended to their features, the scaled
        scores ``(u - center)^T w / scale`` it squares, and ``scale`` (K,). The feature is the
        squared distance to the plane through ``center`` (the node's mean), so it turns with the
        plane: a fit of ``[affine, ((u - center)^T w / scale)^2]`` sees curvature across the plane
        the search is moving, which is what a cut along it would separate. ``scale`` is the node's
        standard deviation along ``w`` (``spread_along``) unless fixed, which makes the feature
        about as large as the whitened affine features at any depth and any aspect of the node: a
        raw square of a node of width ``sigma`` scales as ``sigma^4``, which the ridge ``lam`` of the
        affine features swamps and which leaves the Gram singular to rounding without a ridge.
        Only the features change: the points, outputs, node layout and ``lam`` are shared, so with
        a fixed ``scale`` the objective is one polynomial function of the plane.
        """
        scale = self.scale if self.scale is not None else self.spread_along(w)
        score = plane_scores(self.U - self.center[self.labels], w[self.labels]) / scale[self.labels]
        out = copy.copy(self)
        out.Phi = xp.concatenate([self.Phi, (score**2)[:, None]], axis=1)
        out._blocks = {id(out.Phi): [out.Phi[rows] for _, rows in self.groups], id(self.Y): self._blocks[id(self.Y)]}
        return out, score, scale

    def spread_along(self, w: Array) -> Array:
        """(K,) each node's standard deviation of ``u^T w`` (1 for whitened points), 1 where it is not finite and positive."""
        if self.spread is None:
            return xp.ones(int(w.shape[0]))
        s = xp.sqrt(xp.sum(det_einsum("kij,kj->ki", self.spread, w) ** 2, axis=1))
        return xp.where(xp.isfinite(s) & (s > 0), s, 1.0)

    def reduce(self, a: Array) -> Array:
        """Per-node sums of the rows of ``a`` (N, ...)."""
        if IS_CUPY_BACKEND:
            flat = a.reshape(a.shape[0], -1).astype(xp.float64, copy=False)
            out = segment_cross(flat, None, self.starts, self.counts, layout=self._layout)[:, :, 0]
            return out.reshape(-1, *a.shape[1:])
        return segment_sum(a, self.starts)

    def cross(self, A: Array, B: Array, w: Array | None = None) -> Array:
        """(K, a, b) per-node products ``A_k^T diag(w_k) B_k`` of row arrays (N, a), (N, b)."""
        if IS_CUPY_BACKEND:
            return segment_cross(A, B, self.starts, self.counts, w, symmetric=A is B, layout=self._layout)
        Ab = self._blocks.get(id(A)) or [A[rows] for _, rows in self.groups]
        # The same block objects for A is B: NumPy then takes its symmetric A^T A path, whose
        # rounding the CPU trees were built with.
        Bb = Ab if B is A else self._blocks.get(id(B)) or [B[rows] for _, rows in self.groups]
        return grouped_cross(self.groups, Ab, Bb, w)

    def gram(self, w: Array | None = None) -> tuple[Array, Array]:
        """The weighted Gram ``Phi^T W Phi`` (K, p, p) and right-hand side ``Phi^T W Y`` (K, p, fd)."""
        return self.cross(self.Phi, self.Phi, w), self.cross(self.Phi, self.Y, w)

    def cut_sums(self, order: Array, pos: Array) -> tuple[Array, ...]:
        """
        Gram, right-hand side and ``sum |y|^2`` of both sides of every cut: ``(GL, BL, CL,
        GR, BR, CR)``, each (K, n_cuts, ...), where cut ``i`` of node ``k`` puts the
        ``pos[k, i]`` lowest rows of ``order`` (rows sorted by score within each node) on
        the left. Cut positions depend only on a node's count, so a count group shares its
        bin edges: each bin's sums are one batched product over its contiguous sorted rows,
        and the sides are prefix and suffix sums over bins. That is one pass over the data
        instead of one per cut, and the right side is summed directly rather than taken
        from the node total by subtraction (which cancels near a good fit).
        """
        K, m = int(self.counts.shape[0]), int(pos.shape[1])
        p, fd = self.Phi.shape[1], self.Y.shape[1]
        if IS_CUPY_BACKEND:
            # Every (node, bin) is a contiguous run of the score-sorted rows: one call each.
            edges = xp.concatenate([xp.zeros((K, 1), dtype=xp.int64), pos.astype(xp.int64),
                                    self.counts.astype(xp.int64)[:, None]], axis=1)  # fmt: skip
            b_starts = (self.starts[:, None] + edges[:, :-1]).reshape(-1)
            b_counts = xp.diff(edges, axis=1).reshape(-1)
            P, Ys = self.Phi[order], self.Y[order]
            G = segment_cross(P, P, b_starts, b_counts, symmetric=True).reshape(K, m + 1, p, p)
            B = segment_cross(P, Ys, b_starts, b_counts).reshape(K, m + 1, p, fd)
            C = xp.trace(segment_cross(Ys, Ys, b_starts, b_counts, symmetric=True), axis1=1, axis2=2)
            sides = []
            for S in (G, B, C.reshape(K, m + 1)):
                L, R = xp.empty((K, m) + S.shape[2:]), xp.empty((K, m) + S.shape[2:])
                X = int(np.prod(S.shape[2:], dtype=np.int64))
                _split_kernel("bin_sides", K * X, S, L, R, np.int64(K), np.int32(m), np.int64(X))
                sides.append((L, R))
            return tuple(s[0] for s in sides) + tuple(s[1] for s in sides)
        out = [xp.empty(shape) for shape in ((K, m, p, p), (K, m, p, fd), (K, m)) * 2]
        pos_host = np.asarray(to_host(pos))
        y2 = xp.sum(self.Y**2, axis=1)
        for nodes, rows in self.groups:
            c = int(rows.shape[1])
            edges = np.r_[0, pos_host[int(to_host(nodes[0]))], c]
            sorted_rows = order[rows]  # (g, c): each node's rows by increasing score
            P, Yg, y2g = self.Phi[sorted_rows], self.Y[sorted_rows], y2[sorted_rows]
            bins = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]
            G = xp.stack([xp.swapaxes(P[:, a:b], 1, 2) @ P[:, a:b] for a, b in bins], axis=1)
            B = xp.stack([xp.swapaxes(P[:, a:b], 1, 2) @ Yg[:, a:b] for a, b in bins], axis=1)
            C = xp.stack([xp.sum(y2g[:, a:b], axis=1) for a, b in bins], axis=1)
            for slot, S in zip((0, 1, 2), (G, B, C), strict=True):
                out[slot][nodes] = xp.cumsum(S, axis=1)[:, :-1]
                out[slot + 3][nodes] = xp.flip(xp.cumsum(xp.flip(S, axis=1), axis=1), axis=1)[:, 1:]
        return tuple(out)

    def solve(self, G: Array, B: Array) -> Array:
        """
        Ridge solutions ``(G + lam I)^-1 B`` for (K, ..., p, p) Grams (lam fixed per node). Without a
        ridge, a Gram of fewer than ``p`` independent rows gets NaN coefficients, so its cut is
        never chosen; ``min_side`` already rejects such a side.
        """
        p = G.shape[-1]
        lam = self.lam.reshape((-1,) + (1,) * (G.ndim - 1))
        return spd_solve(G + lam * xp.eye(p), B)


def hard_sse(rows: SplitRows, w: Array, z: Array, min_side: int | Array) -> tuple[Array, Array]:
    """
    Direct residual sum of squares of the two hard children ``w^T u < z`` / ``>= z`` (the hard
    objective ``SSE(a, z)`` of the companion), each refit on its own rows (both Grams formed directly, no complementary
    subtraction), and whether both sides keep ``min_side`` points. Used to rank final
    candidates: the prefix-statistic SSE is only a screen (it cancels badly near a good fit).
    The SSE is infinite where a side is short or its fit is not finite (a singular Gram without a
    ridge), so a plane that cannot be judged never wins a comparison: a NaN would lose every one.
    """
    side = plane_scores(rows.U, w[rows.labels]) >= z[rows.labels]
    right = side.astype(xp.float64)
    n_right = rows.reduce(right)
    ok = (n_right >= min_side) & (rows.counts - n_right >= min_side) & xp.isfinite(z)
    sse = xp.zeros(int(rows.counts.shape[0]))
    for mask in (1.0 - right, right):
        G, B = rows.gram(mask)
        beta = rows.solve(G, B)  # (K, p, fd)
        res = rows.Y - det_einsum("np,npf->nf", rows.Phi, beta[rows.labels])
        sse = sse + rows.reduce(mask * xp.sum(res**2, axis=1))
    return xp.where(ok & xp.isfinite(sse), sse, xp.inf), ok


def segment_sum(a: Array, starts: Array) -> Array:
    """
    Sums of the row blocks ``a[starts[i]:starts[i + 1]]`` (the last runs to the end), for any
    number of trailing axes: ``reduce_sum_1d`` (exact per block on CuPy too), and on NumPy
    2-D ``add.reduceat`` for multi-axis input, the form the CPU trees were built with.
    """
    if a.ndim == 1:
        return reduce_sum_1d(a.astype(xp.float64), starts)
    if IS_CUPY_BACKEND:
        return reduce_sum_1d(a, starts)
    return xp.add.reduceat(a.reshape(a.shape[0], -1), starts, axis=0).reshape(-1, *a.shape[1:])


def soft_gates(rows: SplitRows, w: Array, z: Array, T: Array, delta: float) -> tuple[Array, Array, Array]:
    """Floored soft memberships ``(W_L, W_R)`` and ``sigma(s) sigma(-s)``, with ``s = (w^T u - z) / T``."""
    if IS_CUPY_BACKEND:  # one fused pass instead of about a dozen elementwise kernels
        WL, WR, sp_sm = (xp.empty(int(rows.U.shape[0])) for _ in range(3))
        _split_kernel("soft_gates", int(rows.U.shape[0]),
                     rows.U, rows.labels, w, z, T, np.float64(delta), WL, WR, sp_sm, np.int64(rows.U.shape[0]),
                     np.int32(rows.U.shape[1]))  # fmt: skip
        return WL, WR, sp_sm
    out = tuple(np.empty(int(rows.U.shape[0])) for _ in range(3))
    _cpu_soft_gates()(np.ascontiguousarray(rows.U), np.ascontiguousarray(rows.labels), np.ascontiguousarray(w),
                      np.ascontiguousarray(z), np.ascontiguousarray(T), float(delta), *out)  # fmt: skip
    return out


_CPU_SOFT_GATES = None


def _cpu_soft_gates():
    """
    ``soft_gates`` on the CPU as one serial Numba pass over the rows (compiled on first use): the
    score, the stable logistic of ``sigmoid`` and the floors without about ten temporaries.
    Serial on purpose: the soft search makes thousands of calls, many on small batches, and
    starting a parallel region per call costs more than the serial loop saves.
    """
    global _CPU_SOFT_GATES
    if _CPU_SOFT_GATES is None:
        import numba as nb

        @nb.njit(cache=True, error_model="numpy")  # IEEE inf/NaN on division by zero, as NumPy and CUDA
        def gates(U, lab, w, z, T, delta, WL, WR, sp_sm):  # pragma: no cover - compiled
            for i in range(U.shape[0]):
                k = lab[i]
                s = 0.0
                for j in range(U.shape[1]):
                    s += U[i, j] * w[k, j]
                s = (s - z[k]) / T[k]
                e = np.exp(-abs(s))
                big, small = 1.0 / (1.0 + e), e / (1.0 + e)
                sp = big if s >= 0 else small
                sm = big if -s >= 0 else small
                WL[i] = delta + (1 - 2 * delta) * sm
                WR[i] = delta + (1 - 2 * delta) * sp
                sp_sm[i] = sp * sm

        _CPU_SOFT_GATES = gates
    return _CPU_SOFT_GATES


SOFT_NN_POINTS = 512  # the reference ART's cap on the points its temperature looks at
_CPU_MEDIAN_NN = None


def median_neighbour_distance(rows: SplitRows) -> Array:
    """
    (K,) the median, over each node's first ``SOFT_NN_POINTS`` points, of the distance from a point
    to its nearest other point (NaN below two points): the length of the reference ART's
    ``median_nn`` temperature. The first rows stand in for its random subset; a node's points are
    uniform in it, so both estimate the same median. Distances come from coordinate differences,
    not from ``|a|^2 + |b|^2 - 2 a.b``, which cancels for a thin node far from the origin. CPU only.
    """
    global _CPU_MEDIAN_NN
    if IS_CUPY_BACKEND:
        raise NotImplementedError("ARTSettings.soft_temperature_scale='median_nn' has no GPU kernel; use 'std'.")
    if _CPU_MEDIAN_NN is None:
        import numba as nb

        @nb.njit(cache=True)
        def median_nn(U, starts, counts, cap, out):  # pragma: no cover - compiled
            for k in range(starts.shape[0]):
                m, s0 = min(counts[k], cap), starts[k]
                if m < 2:
                    out[k] = np.nan
                    continue
                nn = np.empty(m)
                for i in range(m):
                    best = np.inf
                    for j in range(m):
                        if j != i:
                            acc = 0.0
                            for c in range(U.shape[1]):
                                diff = U[s0 + i, c] - U[s0 + j, c]
                                acc += diff * diff
                            best = min(best, acc)
                    nn[i] = np.sqrt(best)
                out[k] = np.median(nn)

        _CPU_MEDIAN_NN = median_nn
    out = np.empty(len(rows.counts))
    _CPU_MEDIAN_NN(np.ascontiguousarray(rows.U), rows.starts.astype(np.int64), rows.counts.astype(np.int64),
                   SOFT_NN_POINTS, out)  # fmt: skip
    return out


_SPLIT_MODULE = None


def _split_kernel(name: str, n_threads: int, *args) -> None:
    """Launch one of the split-search kernels (``src/kernels/art_split_search.cu``) over ``n_threads`` threads; compiled on first use."""
    global _SPLIT_MODULE
    if _SPLIT_MODULE is None:
        _SPLIT_MODULE = kernels.module("art_split_search")
    if n_threads:
        args = tuple(xp.ascontiguousarray(a) if isinstance(a, xp.ndarray) else a for a in args)
        _SPLIT_MODULE.get_function(name)(((n_threads + 255) // 256,), (256,), args)


def soft_step(rows: SplitRows, w, z, obj: "SoftObjective", T, n, delta, active, stops, trials: int):
    """
    One soft-search descent step on the GPU: ``soft_node_prep`` projects the gradient and sets
    ``alpha = T / |g|``; then, for the first four halvings ``alpha 2^-m`` and again for the rest
    (m < ``trials``, only for nodes still waiting), ``soft_trial_terms`` and a segmented sum
    evaluate the frozen loss (``frozen_loss``) of every trial at once, and ``soft_node_select``
    lets each node take its first trial that passes the Armijo and margin tests, which is the
    step the sequential halving loop on the CPU takes, and count why the others stopped.
    Updates ``w``, ``z``, ``active`` and ``stops`` in place with no host synchronization.
    """
    k, d = w.shape
    N = int(rows.U.shape[0])
    J, g_z, gap, pen, sp_sum = obj.J, obj.g_z, obj.gap, obj.pen, obj.sp_sum
    g_w = xp.ascontiguousarray(obj.g_w)  # projected in place, then read by the selection
    # With fixed features the plane-feature arrays are never read: any double arrays stand in.
    quad = obj.score is not None
    e, b, center, scale = (obj.e, obj.b, rows.center, obj.scale) if quad else (obj.rL, obj.pen, w, obj.pen)
    gn2, alpha, margin = xp.empty(k), xp.empty(k), xp.empty(k)
    finite = xp.empty(k, dtype=xp.bool_)
    inv_t, z_t = xp.empty((k, trials)), xp.empty((k, trials))
    eps = float(np.finfo(np.float64).eps)
    _split_kernel("soft_node_prep", k, w, g_w, z, g_z, J, gap, T, active, gn2, alpha, margin, finite, inv_t, z_t,
                 np.int32(k), np.int32(d), np.int32(trials), np.float64(eps))  # fmt: skip
    # Trials in two groups, the second only for nodes still waiting (most step by trial 3).
    stepped = xp.zeros(k, dtype=xp.bool_)
    groups = [(0, min(4, trials))] + ([(4, trials - 4)] if trials > 4 else [])
    for gi, (m0, mt) in enumerate(groups):
        terms = xp.empty((N, mt))
        _split_kernel("soft_trial_terms", N, rows.U, rows.labels, w, g_w, inv_t, z_t, alpha, T, np.float64(delta),
                     obj.rL, obj.rR, active, finite, stepped, terms, np.int64(N), np.int32(d), np.int32(trials),
                     np.int32(m0), np.int32(mt), center, scale, e, b, np.int32(quad))  # fmt: skip
        S = rows.reduce(terms)  # (k, mt)
        _split_kernel("soft_node_select", k, w, z, g_w, inv_t, z_t, S, pen, n, J, gn2, alpha, margin, finite,
                     sp_sum, T, active, stepped, stops, np.int32(k), np.int32(d), np.int32(trials), np.int32(m0),
                     np.int32(mt), np.int32(int(gi == len(groups) - 1)))  # fmt: skip


class SoftObjective(NamedTuple):
    """
    ``soft_objective`` at each node's plane: ``J`` (K,), its gradient ``g_w`` (K, d) and
    ``g_z`` (K,), and what the line search's frozen trials need: both children's squared
    residuals ``rL``, ``rR`` (N,), the ridge penalty ``pen`` (K,), the inner solves'
    suboptimality estimate ``gap`` (K,) and each node's sum of ``sigma(s) sigma(-s)``
    ``sp_sum`` (K,). With a plane feature (``SplitRows.center``), a trial plane moves the
    feature by ``dq = q_t - q`` on each row and a child's frozen residual ``|E - dq beta_q|^2``
    is ``r - 2 dq e + dq^2 b``: ``score`` (N,) is ``(u - center)^T w / scale``, ``scale`` (K,)
    the feature's fixed length, ``e`` (N, 2) each row's ``<E, beta_q>`` and ``b`` (K, 2) each
    node's ``|beta_q|^2`` (left, right), with ``beta_q`` the feature's coefficients. All four are
    None with fixed features.
    """

    J: Array
    g_w: Array
    g_z: Array
    rL: Array  # noqa: N815 - the kernels' and formulas' names
    rR: Array  # noqa: N815
    pen: Array
    gap: Array
    sp_sum: Array
    score: Array | None = None
    scale: Array | None = None
    e: Array | None = None
    b: Array | None = None

    def subset(self, nodes: Array, at: Array) -> "SoftObjective":
        """The objective of ``nodes`` alone, whose rows are ``at`` (``SplitRows.subset``)."""
        per_row = ("rL", "rR", "score", "e")
        return SoftObjective(**{name: None if a is None else a[at if name in per_row else nodes]
                                for name, a in self._asdict().items()})  # fmt: skip


def soft_objective(rows: SplitRows, w: Array, z: Array, T: Array, delta: float) -> SoftObjective:
    """
    The consistent soft objective ``J = min_B F`` per node (``J_h`` in the companion) and its
    gradient in ``(w, z)`` (not yet projected to ``|w| = 1``). With ``B`` at its minimizer, the
    envelope theorem leaves only the explicit derivatives: through the gates,
    ``dJ/ds_i = (r_R,i - r_L,i) (1 - 2 delta) sigma sigma' / n``, and with a plane feature
    ``q_i = ((u_i - center)^T w / scale)^2`` also through the features, ``dJ/dq_i = -2 (W_L
    <E_L,i, beta_Lq> + W_R <E_R,i, beta_Rq>) / n`` with ``dq_i/dw = 2 (u_i - center)^T w (u_i -
    center) / scale^2``. ``scale`` must be fixed (``SplitRows.scale``, or 1 for whitened points):
    a scale that followed ``w`` would add its own derivative.
    The suboptimality estimate is ``sum_s tr(R^T H^-1 R) / n`` with ``R = Phi^T W (Y - Phi B) -
    lam B`` formed from the data residual, not as ``Phi^T W Y - (H + lam I) B`` from the sums,
    which cancels to rounding noise near a fit.
    """
    if IS_CUPY_BACKEND:
        return _soft_objective_fused(rows, w, z, T, delta)
    score = scale = None
    if rows.center is not None:
        rows, score, scale = rows.at_plane(w)
    n = rows.counts.astype(xp.float64)
    lab = rows.labels
    WL, WR, sp_sm = soft_gates(rows, w, z, T, delta)
    res, pen, gap, e, b = [], 0.0, 0.0, [], []
    for Wt in (WL, WR):
        H, Bs = rows.gram(Wt)
        beta = rows.solve(H, Bs)
        E = rows.Y - det_einsum("np,npf->nf", rows.Phi, beta[lab])
        res.append(xp.sum(E**2, axis=1))
        pen = pen + rows.lam * xp.sum(beta**2, axis=(1, 2))
        R = rows.cross(rows.Phi, E, Wt) - rows.lam[:, None, None] * beta
        gap = gap + xp.sum(R * rows.solve(H, R), axis=(1, 2)) / n
        if score is not None:  # the plane feature is the last column
            e.append(xp.sum(E * beta[lab, -1], axis=1))
            b.append(xp.sum(beta[:, -1] ** 2, axis=1))
    rL, rR = res
    J = (rows.reduce(WL * rL + WR * rR) + pen) / n
    a = (rR - rL) * (1 - 2 * delta) * sp_sm / T[lab] / n[lab]
    G = a[:, None] * rows.U
    if score is not None:
        e, b = xp.stack(e, axis=1), xp.stack(b, axis=1)
        c = -4 * (WL * e[:, 0] + WR * e[:, 1]) * score / scale[lab] / n[lab]
        G = G + c[:, None] * (rows.U - rows.center[lab])
    else:
        e = b = None
    return SoftObjective(J, rows.reduce(G), -rows.reduce(a), rL, rR, pen, gap, rows.reduce(sp_sm), score, scale, e, b)


def frozen_loss(rows: SplitRows, obj: SoftObjective, w: Array, z: Array, T: Array, delta: float) -> Array:
    """
    (K,) the soft loss ``F`` of the trial planes ``(w, z)`` with each child's coefficients frozen
    at ``obj``'s plane: an upper bound on ``J`` there, which re-minimizes them, and the line
    search's trial value (``soft_trial_terms`` on the GPU).
    """
    WL, WR, _ = soft_gates(rows, w, z, T, delta)
    rL, rR = obj.rL, obj.rR
    if obj.score is not None:
        lab = rows.labels
        dq = (plane_scores(rows.U - rows.center[lab], w[lab]) / obj.scale[lab]) ** 2 - obj.score**2
        rL = rL - 2 * dq * obj.e[:, 0] + dq**2 * obj.b[lab, 0]
        rR = rR - 2 * dq * obj.e[:, 1] + dq**2 * obj.b[lab, 1]
    return (rows.reduce(WL * rL + WR * rR) + obj.pen) / rows.counts.astype(xp.float64)


def _soft_objective_fused(rows: SplitRows, w: Array, z: Array, T: Array, delta: float) -> SoftObjective:
    """
    ``soft_objective`` on the GPU in about 20 launches instead of about 100: both children
    share each segmented product, solve and residual pass, and every per-node sum of the
    objective and gradient comes from one reduction of ``soft_row_terms``.
    """
    score = scale = None
    if rows.center is not None:
        rows, score, scale = rows.at_plane(w)
    n = rows.counts.astype(xp.float64)
    N, (k, d), fd = int(rows.U.shape[0]), w.shape, rows.Y.shape[1]
    p = rows.Phi.shape[1]
    WL, WR, sp_sm = soft_gates(rows, w, z, T, delta)
    W = xp.stack([WL, WR])  # (2, N)
    H = segment_cross(rows.Phi, rows.Phi, rows.starts, rows.counts, W, symmetric=True, layout=rows._layout)
    Bs = segment_cross(rows.Phi, rows.Y, rows.starts, rows.counts, W, layout=rows._layout)  # (2, k, p, fd)
    H = H + rows.lam[None, :, None, None] * xp.eye(p)
    L = spd_factor(H)  # each child's system is factored once and used for both solves
    beta = spd_solve_factored(L, Bs)
    E, r = xp.empty((2, N, fd)), xp.empty((2, N))
    _split_kernel("soft_residuals", 2 * N, rows.Phi, rows.Y, rows.labels, beta, E, r, np.int64(N), np.int32(p),
                 np.int32(fd), np.int32(k))  # fmt: skip
    pen = rows.lam * xp.sum(beta**2, axis=(0, 2, 3))
    R = segment_cross(rows.Phi, E, rows.starts, rows.counts, W, layout=rows._layout) - rows.lam[None, :, None, None] * beta
    gap = xp.sum(R * spd_solve_factored(L, R), axis=(0, 2, 3)) / n
    e = b = None
    c, center = r[0], w  # never read with fixed features
    if score is not None:  # the plane feature is the last column
        bq = beta[:, :, -1, :]  # (2, k, fd)
        e = xp.ascontiguousarray(xp.sum(E * bq[:, rows.labels], axis=2).T)
        b = xp.ascontiguousarray(xp.sum(bq**2, axis=2).T)
        c = -4 * (WL * e[:, 0] + WR * e[:, 1]) * score / scale[rows.labels] / n[rows.labels]
        center = rows.center
    terms = xp.empty((N, d + 3))
    _split_kernel("soft_row_terms", N, rows.U, rows.labels, WL, WR, sp_sm, r, T, n, np.float64(delta), terms,
                 np.int64(N), np.int32(d), c, center, np.int32(score is not None))  # fmt: skip
    S = rows.reduce(terms)  # (k, d + 3)
    J = (S[:, 0] + pen) / n
    return SoftObjective(J, S[:, 1 : d + 1], -S[:, d + 1], r[0], r[1], pen, gap, S[:, d + 2], score, scale, e, b)


def unit_rows(a: Array) -> Array:
    """Rows of ``a`` scaled to unit length; zero or non-finite rows become NaN (an invalid split)."""
    norm = xp.linalg.norm(a, axis=-1, keepdims=True)
    ok = xp.isfinite(norm) & (norm > 0)
    return xp.where(ok, a / xp.where(ok, norm, 1.0), xp.nan)


def sigmoid(s: Array) -> Array:
    """The logistic function without overflow for large ``|s|`` and without clipping."""
    e = xp.exp(-xp.abs(s))
    return xp.where(s >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def interleave(a: Array, b: Array, first: Array) -> Array:
    """Rows of ``a`` where ``first`` is True and rows of ``b`` elsewhere, in order."""
    out = xp.empty((int(first.shape[0]), *a.shape[1:]), dtype=a.dtype)
    out[first] = a
    out[~first] = b
    return out
