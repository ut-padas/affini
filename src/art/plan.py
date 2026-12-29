"""``ARTPlan``: one ART batch from fit and validation to accepted leaves and children."""

import contextlib
import copy
import logging
import math
from typing import NamedTuple

import numpy as np

from src import IS_CUPY_BACKEND, Array, get_mpi_rank, to_host, xp
from src.art.constants import (
    ACCEPTED,
    FAILED,
    INSUFFICIENT_SAMPLING,
    LEVEL_SET_PER_DIMENSION,
    MAX_DEPTH,
    MAX_DEPTH_LIMIT,
    NOT_PERFORMED,
    PASSED,
    PURPOSE_DIRECTION,
    PURPOSE_TRAIN,
    PURPOSE_VALIDATION,
    SPLIT_FAILED,
    TERMINAL_REASONS,
)
from src.art.geometry import Domain, Roots, gap_cuts, plane_scores
from src.art.rng import box_muller, counter_uniform, node_keys
from src.art.routing import RoutingTable
from src.art.sampling import HitAndRunSampler, NodePolytopes
from src.art.split_search import (
    SplitRows,
    frozen_loss,
    hard_sse,
    interleave,
    median_neighbour_distance,
    segment_sum,
    soft_objective,
    soft_step,
    unit_rows,
)
from src.components.acceptance import tolerance_vector
from src.components.local_models import ClusterFitData, deploy_leaves, output_columns
from src.components.sampling import (
    ClusterPoints,
    augment_clusters,
    augmentation_targets,
)
from src.components.splitting import SplitData
from src.core.clusters import ClusterBatch, ParamSpec
from src.core.plan import DeviceBatch
from src.numerics import (
    det_einsum,
    det_matmul,
    reduce_max_1d,
    reduce_sum_1d,
    repeats,
    run_fused_mahalanobis_projection,
    sort_by_block_then_value,
)


class NodeFrame(NamedTuple):
    """
    Each node's mean and covariance eigendecomposition (``cov`` is the unnormalized
    scatter, so ``evals`` are n times the covariance's), and, when a setting needs them, the
    whitening ``white = E Lambda^-1/2`` (K, d, d), ``root = Lambda^1/2`` (K, d) and the whitened
    points ``V = white^T (u - mean)`` (N, d), with ``Lambda`` the covariance's eigenvalues plus
    ``1e-14`` of their sum, so a node that is numerically flat in a direction still has a finite frame.
    """

    mean: Array
    evals: Array
    evecs: Array
    white: Array | None = None
    root: Array | None = None
    V: Array | None = None


logger = logging.getLogger(__name__)
_defaults_noted = False


def _note_unset_defaults(given, used) -> None:
    """Log once per process, on rank 0, the leaf-dependent defaults a run takes and how to select the uniform ones."""
    global _defaults_noted
    names = ("sample_multiplier", "min_node_points", "soft_iters", "soft_temperature", "soft_coordinates", "moment_directions")
    unset = [name for name in names if getattr(given, name) is None]
    if given.sample_multiplier is not None and "min_node_points" in unset:
        unset.remove("min_node_points")  # 0 for every leaf model
    if _defaults_noted or not unset or get_mpi_rank() != 0:
        return
    _defaults_noted = True
    logger.warning(
        "ART settings not given take defaults that depend on the leaf model: "
        + ", ".join(f"{name}={getattr(used, name)!r}" for name in unset)
        + ". For m = 50 and the unwhitened search with any leaves, pass ARTSettings(sample_multiplier=50, soft_iters=200, "
        'soft_temperature=0.1, soft_coordinates="raw", moment_directions=False). A smaller sample_multiplier gives larger '
        "errors at the same tolerance: tighten the tolerance, or raise it, where that matters."
    )


# --- The plan ------------------------------------------------------------------------
class ARTPlan:
    """
    ART's members of ``src.core.plan.Plan`` (the shared executor is
    ``src.engine.refinement.refine_rank``). ``counters`` accumulates this rank's
    split diagnostics (reported as ``profiling_stats["art"]``).

    In the split methods, ``w`` (K, d) holds each plane's unit normal and ``z`` (K,) its
    offset, the plane ``(a, z)`` of the companion, as in ``src.art.split_search``; the split
    records store them as ``normal`` and ``offset``.
    """

    batch_floor = 1_000
    keeps_fallback_leaves = True  # a node stopped above tolerance keeps its model, terminal_reason != accepted

    def __init__(self, config, d: int, fd: int, domain: Domain, roots: Roots):
        self.config, self.d, self.fd = config, d, fd
        self.domain, self.roots = domain, roots
        s = config.resolved_art()
        self.settings = s
        _note_unset_defaults(config.art, s)
        self.model = config.components().local_model
        # p in the companion: coefficients of one output's leaf model (d + 1 for an affine leaf).
        self.n_coefficients = self.model.n_features(d)
        self.convex_sampling = s.sampling == "convex_combination"
        # Every node's training budget, n in the companion: ceil(m p) (m: sample_multiplier), or the minimum if larger.
        self.n_target = 0 if self.convex_sampling else max(math.ceil(s.sample_multiplier * self.n_coefficients), s.min_node_points)
        # The split searches rank and move planes with the affine proxy (_search_rows) instead of the leaf model.
        start = s.affine_search_from
        self.affine_proxy = start is not None and self.n_coefficients >= start and self.n_coefficients != d + 1
        # The split strategy's curvature estimate suggests directions to the split search. It needs points in every
        # direction, so they grow with d, but at most half a node's, or they would stop being the ones that trace a
        # level set. A node of convex sampling has no fixed size, and keeps the strategy's own count.
        self.splitter = config.components().split_strategy.with_min_level_set(min(LEVEL_SET_PER_DIMENSION * d, self.n_target // 2))
        self.n_val = int(s.validation_samples)
        minimum = max(self.n_coefficients, s.min_side_points, math.ceil(s.min_side_fraction * self.n_target))
        if not self.convex_sampling and self.n_target < 2 * minimum:
            raise ValueError(
                f"ART nodes get {self.n_target} training points, fewer than twice the "
                f"minimum side size {minimum}: no split could ever be made. Raise "
                f"art.sample_multiplier or lower the minimum child size."
            )
        if config.max_levels > MAX_DEPTH_LIMIT:
            raise ValueError(f"ART supports max_levels <= {MAX_DEPTH_LIMIT}; got {config.max_levels}.")
        self.sampler = HitAndRunSampler(domain, roots, s.walk_steps, s.max_walk_steps, s.mixing_z)
        node_pts = max(self.n_target, 2 * config.min_pts_per_cluster) + self.n_val
        self.steal_settings = {
            "min_load": s.steal_min_load or 4 * node_pts,
            "steal_size": s.steal_size or 2 * node_pts,
            "lease_received": True,
            "work_sizes": self.work_sizes,  # one work unit for loads, eligibility and grants
        }
        self.counters = {
            "splits": 0, "split_failed": 0, "rank_deficient": 0, "insufficient_sampling": 0,
            "soft_fallback": 0, "soft_gradient_converged": 0, "soft_line_search_stalled": 0,
            "soft_gate_saturated": 0, "soft_nonfinite": 0, "soft_iteration_limit": 0, "soft_reverted": 0,
        }  # fmt: skip

    def minimum_side(self, counts: Array) -> Array:
        """Minimum inherited rows per child before the node's next top-up."""
        return xp.maximum(self.settings.min_side_points, xp.ceil(counts * self.settings.min_side_fraction).astype(xp.int64))

    def work_sizes(self, counts: np.ndarray) -> np.ndarray:
        """Points each queued node will occupy on the device: after top-up (or augmentation) and validation."""
        if self.convex_sampling:
            return np.asarray(to_host(augmentation_targets(xp.asarray(counts), self.config.min_pts_per_cluster)))
        return np.maximum(counts, self.n_target) + self.n_val

    def bytes_per_point(self) -> int:
        """
        Peak device bytes per processed point (training, validation and split work arrays).
        The bins and soft searches' per-node candidate arrays (``n_bins - 1`` Grams per side, the screen) are
        charged to the fewest points a node can hold, so small nodes do not undercount.
        Carried constraints are charged per point (``2 h (d+1)``), which overestimates deep
        trees several times over, on purpose: charging them per node admits batches that
        nearly fill the card, and a driver that pages a full card to host memory (as under
        WSL) builds the same tree several times slower.
        """
        d, fd, h = self.d, self.fd, self.config.max_levels + 1
        p = self.n_coefficients
        g = fd * d if self.config.requires_grad_everywhere else 0
        search = 0
        if self.settings.split_search != "gap":
            # Gathered feature and output blocks (one copy of each) for the batched Grams.
            search = 2 * (p + fd) + 4
            nb = self.settings.n_bins
            D = self.settings.n_directions + 2 * self.settings.moment_directions + self.affine_proxy
            per_node = 3 * (nb - 1) * (p * p + p * fd + 1) + 2 * D * (nb - 1)
            search += -(-per_node // max(1, int(self.work_sizes(np.zeros(1, np.int64))[0])))
            # The whitened points, and the pHd matrix's weighted copy of them and residual.
            whiten = self.settings.soft_coordinates == "whitened" or self.settings.moment_directions or self.affine_proxy
            search += d * whiten + (d + 2) * self.settings.moment_directions
            # The proxy's residual, its features without and with the plane feature, the centred
            # points the feature is formed from, and the plane feature's per-row terms.
            search += (fd + 3 * d + 6) * self.affine_proxy
        return 8 * (4 * d + 3 * fd + 2 * g + 2 * h * (d + 1) + 12 + search)

    @property
    def label(self) -> str:
        return f"ART ({self.settings.split_search} splits, {self.settings.roots} roots)"

    def leaf_columns(self, model) -> dict[str, ParamSpec]:
        cols = output_columns(model, self.d, self.fd)
        if not self.settings.store_trust_matrix:
            del cols["trust_matrix"]
        return {
            **cols,
            "root": ParamSpec((), np.int64),
            "locational_code": ParamSpec((), np.int64),
            "terminal_reason": ParamSpec((), np.int8),
            "validation_status": ParamSpec((), np.int8),
        }

    def split_columns(self) -> dict[str, ParamSpec]:
        """A split record: the node ``(root, locational_code)`` and its plane ``(a, z)``, the unit ``normal`` and ``offset``."""
        return {
            "root": ParamSpec((), np.int64),
            "locational_code": ParamSpec((), np.int64),
            "normal": ParamSpec((self.d,)),
            "offset": ParamSpec(()),
        }

    def constraint_rows(self, queue: ClusterBatch) -> int:
        """Children carry one more constraint row than the deepest parent."""
        return int(queue.depth.max()) + 1

    def batch_end(self, cumsum: np.ndarray, start: int, index: int, batch_size: int) -> int:
        """
        The longest run of whole nodes that fits ``batch_size``, or one oversized node alone,
        so the trees do not depend on batch boundaries.
        """
        before = int(cumsum[start - 1]) if start else 0
        end = int(np.searchsorted(cumsum, before + batch_size, side="right"))
        return min(max(end, start + 1), len(cumsum))

    def profile(self) -> dict:
        return {"art": dict(self.counters)}

    def merge_results(self, merged: dict, profile: dict, per_rank: list[dict]) -> None:
        """Build the routing table from every rank's split records and total the leaf statuses and counters."""
        nodes = {k[len("split:"):]: to_host(merged.pop(k)) for k in list(merged) if k.startswith("split:")}
        routing = RoutingTable.build(
            self.domain, self.roots, merged["root"], merged["locational_code"],
            nodes["root"], nodes["locational_code"], nodes["normal"], nodes["offset"],
        )  # fmt: skip
        merged["routing"] = routing.arrays()
        reasons = np.bincount(to_host(merged["terminal_reason"]).astype(np.int64), minlength=len(TERMINAL_REASONS))
        profile["terminal_reasons"] = dict(zip(TERMINAL_REASONS, map(int, reasons), strict=True))
        profile["num_split_nodes"] = int(nodes["root"].shape[0])
        profile["art"] = {k: sum(ps.get("art", {}).get(k, 0) for ps in per_rank) for k in self.counters}

    def initial_queue(self, X: np.ndarray, F: np.ndarray, G: np.ndarray | None, labels: None = None) -> ClusterBatch:
        """Every root as a queued node (possibly with no points), points sorted by root; roots replace labels."""
        root = to_host(self.roots.root_of(self.domain.normalize(xp.asarray(X)))).astype(np.int64)
        order = np.argsort(root, kind="stable")
        R = self.roots.n_roots
        return ClusterBatch(
            X[order], F[order], G[order] if G is not None else None,
            np.bincount(root, minlength=R).astype(np.int64),
            root=np.arange(R, dtype=np.int64), locational_code=np.ones(R, dtype=np.int64),
            constraints=np.zeros((R, 0, self.d + 1)),
        )  # fmt: skip

    def process_batch(self, batch: DeviceBatch, *, components, evaluator, accepted, splits, next_level,
                      timer=None) -> dict[str, int]:  # fmt: skip
        """
        Top up, fit, deploy, validate and split one batch of nodes, appending leaves to
        ``accepted``, split records to ``splits`` and children to ``next_level``. ``batch.progress()`` is called between bounded chunks
        of long split work so steal requests are answered meanwhile. ``timer(key)`` (the
        executor's profiler phases) times each stage under the shared phase keys: sampling
        as ``time_augment``, statistics and fit as ``time_error_calc``, deploying leaves as
        ``time_good_trust_matrix``, splitting as ``time_bad_split``.
        """
        timer = timer or (lambda key: contextlib.nullcontext())
        cfg = self.config
        # Per-node columns before the first progress() call, which may hand later nodes away.
        q, cut = batch.queue, batch.cut
        depth, root, locational_code = xp.asarray(q.depth[cut]), xp.asarray(q.root[cut]), xp.asarray(q.locational_code[cut])
        constraints, progress = xp.asarray(q.constraints[cut]), batch.progress
        counts = batch.counts
        X, F, G = batch.take()
        model = components.local_model
        acceptance, trust_region = components.acceptance, components.trust_region
        K = int(counts.shape[0])
        keys = node_keys(cfg.seed, root, locational_code)
        geo = NodePolytopes(root, depth, keys, constraints, PURPOSE_TRAIN)
        stats = {"generated": 0, "fallback_clusters": 0, "fallback_pts": 0}

        # 1. Training points: inherited ones, then new ones inside the polytope.
        with timer("time_augment"):
            # Convex-combination sampling keeps each node's points, except that an empty root (possible for grid or
            # Voronoi cells) is sampled up to 2 * n_coefficients points so it can be fitted.
            n_train = (
                xp.where(counts == 0, 2 * self.n_coefficients, counts) if self.convex_sampling else xp.maximum(counts, self.n_target)
            )
            aug = augment_clusters(X, F, G, counts, n_train, self.sampler, evaluator, None, polytopes=geo)
            Xt, Ft, Gt, labels = aug.X, aug.F, aug.G, aug.labels
            stats["generated"] += 0 if aug.X_new is None else int(aug.X_new.shape[0])
            starts = xp.r_[0, xp.cumsum(n_train)[:-1]]
            del aug
            insufficient = geo.insufficient if geo.insufficient is not None else xp.zeros(K, dtype=bool)
            Xv = Fv = Gv = None
            if self.n_val:
                geo_v = NodePolytopes(root, depth, keys, constraints, PURPOSE_VALIDATION)
                Xv = self.sampler.sample(ClusterPoints(X, counts, polytopes=geo_v), xp.full(K, self.n_val))
                Fv, Gv = evaluator(Xv, need_grad=Gt is not None)
                stats["generated"] += int(Xv.shape[0])
                insufficient = insufficient | geo_v.insufficient
            self.counters["insufficient_sampling"] += int(xp.sum(insufficient))

        # 2. Statistics and fit on the training points only.
        with timer("time_error_calc"):
            mus = reduce_sum_1d(Xt, starts) / n_train[:, None]  # the node centres c
            if cfg.requires_f_centroids or cfg.requires_grad_centroids:
                f_mus, g_mus = evaluator(mus, need_grad=cfg.requires_grad_centroids)
            else:  # no component reads f(c): column "f" is NaN rather than an oracle call
                f_mus, g_mus = xp.full((K, self.fd), xp.nan), None
            fit = ClusterFitData(X=Xt, F=Ft, G=Gt, labels=labels, starts=starts, counts=n_train,
                                 centroids=mus, f_c=f_mus, g_c=g_mus)  # fmt: skip
            params = model.fit(fit)
            F_hat = model.evaluate({**params, "centroids": mus, "f": f_mus}, Xt, labels)
            good, E_abs, E_rel = acceptance(Ft, F_hat, starts, n_train)
            del F_hat

        # 3. Deploy the screened models, then check them on the validation points.
        with timer("time_good_trust_matrix"):
            store_trust_matrix = self.settings.store_trust_matrix
            is_leaf = xp.zeros(K, dtype=bool)
            status_v = xp.full(K, NOT_PERFORMED, dtype=xp.int8)
            good_idx = xp.nonzero(good)[0]
            # Set after validation below: a node whose chains drifted is reported as such
            # whatever its validation said, since its points need not represent its cell.
            if int(good_idx.shape[0]) > 0:
                leaves = deploy_leaves(model, trust_region, acceptance, fit, good_idx, params, E_abs, E_rel, store_trust_matrix=store_trust_matrix)
                if self.n_val and int(leaves.idx.shape[0]) > 0:
                    ok = self._validate(model, leaves, Xv, Fv, components)
                    status_v[leaves.idx] = xp.where(ok, PASSED, FAILED).astype(xp.int8)
                    keep = xp.nonzero(ok)[0]
                    leaves.idx, leaves.rows = leaves.idx[keep], {k: v[keep] for k, v in leaves.rows.items()}
                status_v = xp.where(insufficient, INSUFFICIENT_SAMPLING, status_v).astype(xp.int8)
                self._append_leaves(accepted, leaves, root, locational_code, ACCEPTED, status_v)
                is_leaf[leaves.idx] = True

        # 4. Split the rejected nodes; those that cannot split keep their model as a leaf.
        rejected = ~is_leaf
        fallback = rejected & (depth >= cfg.max_levels)
        to_split = xp.nonzero(rejected & ~fallback)[0]
        failed_split = to_split[:0]
        if int(to_split.shape[0]) > 0:
            with timer("time_bad_split"):
                failed_split, n_gen = self._split(
                    to_split, fit, Xv, Fv, Gv, components, evaluator, keys, depth, root, locational_code,
                    constraints, splits, next_level, progress,
                )  # fmt: skip
            stats["generated"] += n_gen
        status_v = xp.where(insufficient, INSUFFICIENT_SAMPLING, status_v).astype(xp.int8)
        for idx, reason in ((xp.nonzero(fallback)[0], MAX_DEPTH), (failed_split, SPLIT_FAILED)):
            if int(idx.shape[0]) > 0:
                with timer("time_good_trust_matrix"):
                    leaves = deploy_leaves(model, trust_region, acceptance, fit, idx, params, E_abs, E_rel,
                                           retest=False, store_trust_matrix=store_trust_matrix)  # fmt: skip
                self._append_leaves(accepted, leaves, root, locational_code, reason, status_v)
                stats["fallback_clusters"] += int(idx.shape[0])
                stats["fallback_pts"] += int(xp.sum(n_train[idx]))
        stats.update(
            accepted=int(xp.sum(is_leaf)), rejected=K - int(xp.sum(is_leaf)), n_pts=int(Xt.shape[0])
        )
        return stats

    def _validate(self, model, leaves, Xv, Fv, components) -> Array:
        """Whether each deployed leaf passes the acceptance test on its node's validation points."""
        L = int(leaves.idx.shape[0])
        rows = (leaves.idx[:, None] * self.n_val + xp.arange(self.n_val)).ravel()
        labels = repeats(xp.arange(L), xp.full(L, self.n_val))
        F_hat = model.evaluate(leaves.rows, Xv[rows], labels)
        counts = xp.full(L, self.n_val, dtype=xp.int64)
        ok, _, _ = components.acceptance(Fv[rows], F_hat, xp.arange(L) * self.n_val, counts)
        return ok

    def _append_leaves(self, accepted, leaves, root, locational_code, reason: int, status_v) -> None:
        idx = leaves.idx
        accepted.append({
            **leaves.rows,
            "root": root[idx], "locational_code": locational_code[idx],
            "terminal_reason": xp.full(int(idx.shape[0]), reason, dtype=xp.int8),
            "validation_status": status_v[idx],
        })  # fmt: skip

    # --- Splitting -------------------------------------------------------------------

    def _split(self, idx, fit, Xv, Fv, Gv, components, evaluator, keys, depth, root, locational_code, constraints,
               splits, next_level, progress) -> tuple[Array, int]:  # fmt: skip
        """
        Split nodes ``idx`` on their training points plus their (now spent) validation
        points; return the nodes whose split was invalid and the number of new oracle
        points (convex-combination augmentation). Validation points of a failed node may train its
        children, but never validate them. Node ``pi`` gets the children ``2 pi`` (left,
        ``w^T u < z``, ``C_-1`` in the companion) and ``2 pi + 1`` (right, ``C_1``), appended in
        that order.
        """
        d = self.d
        K = int(idx.shape[0])
        sel = xp.zeros(int(fit.counts.shape[0]), dtype=bool)
        sel[idx] = True
        train_rows = sel[fit.labels]
        counts = fit.counts[idx]
        X, F = fit.X[train_rows], fit.F[train_rows]
        G = fit.G[train_rows] if fit.G is not None else None
        n_generated = 0
        if self.n_val:
            # Interleave per node: its training points, then its validation points.
            v_rows = (idx[:, None] * self.n_val + xp.arange(self.n_val)).ravel()
            total = counts + self.n_val
            labels = repeats(xp.arange(K), total)
            pos = xp.arange(int(xp.sum(total))) - (xp.cumsum(total) - total)[labels]
            is_train = pos < counts[labels]
            X = interleave(X, Xv[v_rows], is_train)
            F = interleave(F, Fv[v_rows], is_train)
            G = interleave(G, Gv[v_rows], is_train) if G is not None else None
            counts = total
        if self.convex_sampling:
            # Convex-combination sampling: AFINNI's augmentation (convex combinations, inside the parent's hull and
            # so inside its polytope), with a per-batch stream as in AFINNI.
            targets = augmentation_targets(counts, self.config.min_pts_per_cluster)
            rng = xp.random.default_rng(int(to_host(keys[idx[0]])) % 2**63)
            aug = augment_clusters(X, F, G, counts, targets, self.config.components().sampler, evaluator, rng,
                                   centroids=fit.centroids[idx])  # fmt: skip
            X, F, G, labels, counts = aug.X, aug.F, aug.G, aug.labels, targets
            n_generated = 0 if aug.X_new is None else int(aug.X_new.shape[0])
        elif not self.n_val:
            labels = repeats(xp.arange(K), counts)
        data = SplitData(X=X, F=F, G=G, labels=labels, counts=counts, centroids=fit.centroids[idx],
                         f_c=fit.f_c[idx], g_c=fit.g_c[idx] if fit.g_c is not None else None,
                         hessian_fn=evaluator.hessian_fn)  # fmt: skip
        U = self.domain.normalize(X)
        w, z = self._propose(data, U, components, keys[idx], progress)

        # Verify: the stored predicate defines the children; both keep min_side points.
        scores = plane_scores(U, w[labels])
        order = sort_by_block_then_value(scores, labels)
        right = (scores >= z[labels]).astype(xp.int64)
        starts = xp.r_[0, xp.cumsum(counts)[:-1]]
        n_right = xp.rint(segment_sum(right.astype(xp.float64), starts)).astype(xp.int64)
        cut = counts - n_right
        valid = xp.all(xp.isfinite(w), axis=1) & xp.isfinite(z) & (xp.minimum(cut, n_right) >= self.minimum_side(counts))
        side = plane_scores(U[order], w[labels]) - z[labels] >= 0
        pos = xp.arange(int(labels.shape[0])) - starts[labels]
        if not bool(xp.all((side == (pos >= cut[labels])) | ~valid[labels])):
            raise RuntimeError("An ART split predicate does not reproduce its children.")
        good = xp.nonzero(valid)[0]
        self.counters["splits"] += int(good.shape[0])
        self.counters["split_failed"] += K - int(good.shape[0])
        if int(good.shape[0]) > 0:
            keep = valid[labels][order]
            child_counts = xp.stack([cut[good], counts[good] - cut[good]], axis=1).ravel()
            node, code = idx[good], locational_code[idx[good]]
            row = xp.concatenate([w[good], z[good][:, None]], axis=1)  # left: w^T u <= z; right: -row
            parent_c = constraints[node]
            children_c = xp.stack([
                xp.concatenate([parent_c, row[:, None, :]], axis=1),
                xp.concatenate([parent_c, -row[:, None, :]], axis=1),
            ], axis=1).reshape(2 * int(good.shape[0]), -1, d + 1)  # fmt: skip
            rows_sorted = order[keep]
            next_level.append(
                X[rows_sorted], F[rows_sorted], G[rows_sorted] if G is not None else None, child_counts,
                depth=xp.repeat(depth[node] + 1, 2), root=xp.repeat(root[node], 2),
                locational_code=xp.stack([2 * code, 2 * code + 1], axis=1).ravel(), constraints=children_c,
            )  # fmt: skip
            splits.append({"root": root[node], "locational_code": code, "normal": w[good], "offset": z[good]})
        return idx[~valid], n_generated

    def _propose(self, data: SplitData, U: Array, components, keys: Array, progress) -> tuple[Array, Array]:
        """Planes ``(w, z)`` in ``u`` for every node of ``data`` (invalid ones are caught by the caller)."""
        mode = self.settings.split_search
        V, M = self._metric_basis(data, self.splitter)
        width = xp.asarray(self.domain.width)
        lead = unit_rows(det_einsum("kij,kj->ki", M, V[:, :, -1]) * width)  # scores (x - c)^T M v, in u
        if mode == "gap":
            scores = plane_scores(U, lead[data.labels])
            order = sort_by_block_then_value(scores, data.labels)
            ok, _, z = gap_cuts(scores[order], data.labels, data.counts, self.minimum_side(data.counts)[data.labels])
            return lead, xp.where(ok, z, xp.nan)
        rows = self._split_rows(data, U)
        frame = self._node_frame(rows)
        search_rows = self._search_rows(rows, frame)
        bank = self._direction_bank(rows, lead, V, M, width, keys, frame, search_rows)
        w, z, sse = self._bins_search(rows, bank, search_rows)
        if mode == "soft":
            if progress is not None:
                progress()
            w_bins, z_bins = w, z
            # On the proxy, every plane the soft search keeps leaves p rows per side, so the leaf
            # model can judge it below; the leaf model's own search may cut thinner before top-up.
            minimum = xp.maximum(self.n_coefficients, self.minimum_side(rows.counts)) if self.affine_proxy else None
            if self.settings.soft_coordinates == "whitened":
                w, z = self._whitened_soft_refine(search_rows, w, z, frame, progress, minimum)
            else:
                w, z, _ = self._soft_refine(search_rows, w, z, progress, minimum)
            if self.affine_proxy:
                # The soft search descended the proxy; a plane the leaf model's hard fit judges
                # worse than the bins search's, or cannot judge (infinite SSE), is replaced by it.
                soft_sse, _ = hard_sse(rows, w, z, minimum)
                worse = soft_sse > sse
                self.counters["soft_reverted"] += int(xp.sum(worse))
                w, z = xp.where(worse[:, None], w_bins, w), xp.where(worse, z_bins, z)
        return w, z

    def _metric_basis(self, data: SplitData, splitter) -> tuple[Array, Array]:
        """The split strategy's metric ``M`` and the eigenvectors ``V`` of ``M C M`` (ascending)."""
        M, CovZ = splitter.metric(data)
        return xp.linalg.eigh(CovZ)[1], M

    def _split_rows(self, data: SplitData, U: Array) -> SplitRows:
        """The leaf model's split features and tolerance-scaled outputs, so components combine by their tolerances."""
        fd = data.F.shape[1]
        acc = self.config.components().acceptance
        atol = xp.maximum(tolerance_vector("atol", acc.atol, fd), 0.0)
        rtol = xp.maximum(tolerance_vector("rtol", acc.rtol, fd), 0.0)
        starts = xp.r_[0, xp.cumsum(data.counts)[:-1]]
        Fmax = xp.stack([reduce_max_1d(xp.abs(data.F[:, j]), starts) for j in range(fd)], axis=1)
        scale = xp.maximum(xp.maximum(atol[None, :], rtol[None, :] * Fmax), 1e-300)
        Y = data.F / scale[data.labels]
        if self.model.centred_features:
            mean = reduce_sum_1d(U, starts) / data.counts[:, None]
            dU = U - mean[data.labels]
            radius = xp.sqrt(reduce_sum_1d(xp.sum(dU**2, axis=1), starts) / data.counts)
            Phi = self.model.features(dU / xp.where(radius > 0, radius, 1.0)[data.labels][:, None])
        else:  # affine: [u, 1] on the raw normalized coordinates
            Phi = self.model.features(U)
        return SplitRows(U, Y, Phi, data.labels, data.counts, ridge=1e-8 if self.settings.leaf_fit == "tikhonov" else 0.0)

    def _node_frame(self, rows: SplitRows) -> NodeFrame:
        """
        Each node's ``NodeFrame``, its whitening only for ``soft_coordinates="whitened"``,
        ``moment_directions`` or the affine proxy. The whitening reuses the covariance's eigendecomposition, which the
        direction bank needs anyway: any two whitenings differ by a rotation, and the soft search
        and the moment directions do not change under one.
        """
        mean = rows.reduce(rows.U) / rows.counts[:, None]
        dU = rows.U - mean[rows.labels]
        cov = rows.cross(dU, dU)
        evals, evecs = xp.linalg.eigh(cov)
        s = self.settings
        if s.soft_coordinates != "whitened" and not s.moment_directions and not self.affine_proxy:
            return NodeFrame(mean, evals, evecs)
        n = rows.counts.astype(xp.float64)[:, None]
        lam = xp.maximum(evals / n + 1e-14 * (xp.trace(cov, axis1=1, axis2=2)[:, None] / n), 1e-300)
        root = xp.sqrt(lam)
        white = xp.ascontiguousarray(evecs / root[:, None, :])
        if IS_CUPY_BACKEND:
            V = run_fused_mahalanobis_projection(dU, rows.labels, white)
        else:  # one product per node of a count group, never the (N, d, d) array white[labels]
            V = np.empty_like(dU)
            for nodes, idx in rows.groups:
                V[idx] = dU[idx] @ white[nodes]
        return NodeFrame(mean, evals, evecs, white, root, V)

    def _direction_bank(self, rows: SplitRows, lead, V, M, width, keys, frame: NodeFrame,
                        search_rows: SplitRows) -> Array:  # fmt: skip
        """
        (K, D, d) unit candidate normals in ``u``: the split strategy's leading direction,
        its next eigenvectors, the leading covariance direction of the points, and
        node-keyed random directions to fill ``n_directions`` (``n_dir`` in the companion);
        with ``moment_directions``, two more, the pHd direction and the slope (``_moment_directions``),
        and on the affine proxy one more, the residual's energy direction (``_energy_direction``).
        """
        D, d = self.settings.n_directions, self.d
        dirs = [lead]
        for j in range(2, min(d, 3) + 1):  # further metric eigenvectors span near-tied eigenspaces
            dirs.append(unit_rows(det_einsum("kij,kj->ki", M, V[:, :, -j]) * width))
        evals = frame.evals
        # Points on a lower-dimensional set (e.g. unmixed samples): the fit is then the
        # minimum-norm (lstsq) or ridge-regularized (tikhonov) one along the missing directions,
        # which is worth seeing in the counters.
        self.counters["rank_deficient"] += int(xp.sum(evals[:, 0] <= 1e-12 * xp.maximum(evals[:, -1], 1e-300)))
        dirs.append(frame.evecs[:, :, -1])
        n_rand = max(0, D - len(dirs))
        if n_rand:
            r = counter_uniform(keys[:, None], PURPOSE_DIRECTION, xp.arange(2 * n_rand * d)[None, :])
            g = box_muller(r[:, : n_rand * d], r[:, n_rand * d :]).reshape(-1, n_rand, d)
            dirs.extend(unit_rows(g[:, i]) for i in range(n_rand))
        dirs = dirs[:D]
        if self.settings.moment_directions:
            dirs.extend(self._moment_directions(rows, frame))
        if self.affine_proxy:
            dirs.append(self._energy_direction(search_rows, frame))
        return xp.stack(dirs, axis=1)

    def _moment_directions(self, rows: SplitRows, frame: NodeFrame) -> tuple[Array, Array]:
        """
        Two (K, d) unit normals in ``u`` per node, from the affine fit on the whitened points ``v``
        (mean 0 and covariance I up to the frame's floor, so the fit's slope is the cross-moment
        ``b = (1/n) sum_i v_i y_i``), each mapped back by ``white``:

        - the residual principal Hessian direction: the eigenvector of largest |eigenvalue| of
          ``H = (1/n) sum_i r_i v_i v_i^T``, ``r`` the fit's residual. Several outputs (each scaled
          by its tolerance) give one ``H`` each, and the largest |eigenvalue| among them all picks
          the direction: summing them could cancel opposite curvatures.
        - the slope ``white b = C^-1 cov(u, y)``, the affine fit's gradient in ``u``, of the output
          with the largest ``|b|^2``, the variance its fit explains. A curvature estimate sees no
          more along a curved ridge than across it where the ridge inflects, and the slope is
          largest there. A constant node has slope zero, for which ``unit_rows`` returns NaN and
          the bins search finds no valid cut along the candidate.
        """
        K, d, fd = int(rows.counts.shape[0]), self.d, int(rows.Y.shape[1])
        n = rows.counts.astype(xp.float64)
        V, lab = frame.V, rows.labels
        Yc = rows.Y - (rows.reduce(rows.Y) / n[:, None])[lab]
        b = rows.cross(V, Yc) / n[:, None, None]  # (K, d, fd)
        H = xp.empty((K, fd, d, d))
        for j in range(fd):
            r = Yc[:, j] - xp.sum(V * b[:, :, j][lab], axis=1)
            H[:, j] = rows.cross(V * r[:, None], V) / n[:, None, None]
        ev, E = xp.linalg.eigh(H.reshape(K * fd, d, d))
        top = xp.argmax(xp.abs(ev.reshape(K, fd * d)), axis=1)
        t = E.reshape(K, fd, d, d)[xp.arange(K), top // d, :, top % d]
        steepest = b[xp.arange(K), :, xp.argmax(xp.sum(b**2, axis=1), axis=1)]
        return (unit_rows(det_einsum("kij,kj->ki", frame.white, t)),
                unit_rows(det_einsum("kij,kj->ki", frame.white, steepest)))  # fmt: skip

    def _energy_direction(self, search_rows: SplitRows, frame: NodeFrame) -> Array:
        """
        (K, d) unit normal in ``u`` per node: the eigenvector of largest |eigenvalue| of
        ``H = (1/n) sum_i (|r_i|^2 - mean |r|^2) v_i v_i^T`` on the whitened points ``v``, mapped
        back by ``white``, with ``r`` the proxy's outputs, the residual of the node's leaf fit.
        That residual is orthogonal to every leaf feature, so its slope and its pHd matrix are
        zero and the moment directions cannot see it; its energy is not, and grows along the
        direction the leaf model misfits (in the tails for a quartic term, at the centre for a
        crease). The energy sums the outputs, scaled by their tolerances, so opposite
        curvatures cannot cancel. The direction is exact for points spread evenly in angle;
        a box's corners tilt it, and like every candidate it only seeds the searches.
        """
        n = search_rows.counts.astype(xp.float64)
        lab = search_rows.labels
        r2 = xp.sum(search_rows.Y**2, axis=1)
        c = r2 - (search_rows.reduce(r2) / n)[lab]
        H = search_rows.cross(frame.V * c[:, None], frame.V) / n[:, None, None]
        ev, E = xp.linalg.eigh(H)
        t = E[xp.arange(int(n.shape[0])), :, xp.argmax(xp.abs(ev), axis=1)]
        return unit_rows(det_einsum("kij,kj->ki", frame.white, t))

    def _search_rows(self, rows: SplitRows, frame: NodeFrame) -> SplitRows:
        """
        The rows whose fits rank the bins search's cuts and drive the soft search: ``rows`` (the
        leaf model's features), or from ``ARTSettings.affine_search_from`` coefficients the affine
        proxy, whose fits cost ``(d + 2)^3`` instead of ``p^3`` per system: the same points with
        features ``[v, 1]`` (the whitened points, which span the affine functions of ``u`` with a
        Gram near ``n I`` at any depth) plus the plane feature of the plane being judged
        (``SplitRows.at_plane``, scaled by the node's spread along it) and, as outputs, the
        residual ``y - Phi beta`` of the node's own fit with the leaf model.
        The node's fit lies in both children's model spaces, so the leaf model's two-child SSE is
        the same for the residual as for ``y`` (exactly without a ridge), while a fit of ``y``
        itself would spend its cuts on curvature the leaves fit exactly (a strong quadratic beside
        a weak non-quadratic term). The residual of a term even across the plane (``|t|``,
        ``t^4``) has almost no slope in either half, so an affine fit of it sees almost no gain
        from the right cut and prefers one to the side; the plane feature lets each child fit the
        curvature across the plane, which the leaf model would fit too. The proxy only screens:
        ``_bins_search`` and ``_propose`` judge its planes by the leaf model's hard SSE on ``y``.
        A node whose own fit is not finite (a singular Gram without a ridge) keeps ``y``.
        """
        if not self.affine_proxy:
            return rows
        beta = rows.solve(*rows.gram())  # (K, p, fd)
        fitted = xp.all(xp.isfinite(beta), axis=(1, 2))[rows.labels]
        R = rows.Y - det_einsum("np,npf->nf", rows.Phi, beta[rows.labels])
        R = xp.where(fitted[:, None], R, rows.Y)
        Phi = xp.concatenate([frame.V, xp.ones((int(rows.U.shape[0]), 1))], axis=1)
        spread = frame.root[:, :, None] * frame.evecs.transpose(0, 2, 1)  # white^-1: |spread w|^2 = w^T cov w
        return SplitRows(rows.U, R, Phi, rows.labels, rows.counts, ridge=rows.ridge, center=frame.mean, spread=spread)

    def _bins_search(self, rows: SplitRows, bank: Array, search_rows: SplitRows) -> tuple[Array, Array, Array]:
        """
        The bins search: along every bank direction, evaluate up to ``n_bins - 1`` quantile cuts
        from per-bin sums of ``search_rows`` (``SplitRows.cut_sums``: one data pass per direction),
        keep the ``n_screened`` best per node as a screen, then recompute their SSE directly
        with the leaf model's ``rows`` (``hard_sse``) and return the best ``(w, z)`` and its SSE.
        On the affine proxy each direction's fits see that direction's plane feature, and the
        screen keeps each direction's best cut and takes the ``n_screened`` best directions: the
        proxy's few best cuts are often neighbours along one direction, and the leaf model would
        then never judge a second direction.
        Only cuts between distinct scores that leave ``min_side`` points per side are candidates.
        The SSE is the hard objective ``SSE(a, z)`` of the companion.
        """
        K, D, _ = bank.shape
        n, p = rows.counts, self.n_coefficients
        minimum = xp.maximum(p, self.minimum_side(n))
        # Mixed-size batches pad short rows with repeated boundaries, never extra candidates.
        bins = xp.clip(n // p, 2, self.settings.n_bins)
        nb = int(xp.max(bins))
        b = xp.arange(1, nb)[None, :]
        eligible = (b < bins[:, None]) & (n >= 2 * minimum)[:, None]
        b = xp.minimum(b, bins[:, None] - 1)
        pos = xp.rint(b * n[:, None] / bins[:, None]).astype(xp.int64)
        margin = xp.minimum(minimum, n // 2)
        pos = xp.clip(pos, margin[:, None], (n - margin)[:, None])
        screen = xp.full((K, D, nb - 1), xp.inf)
        z_all = xp.full((K, D, nb - 1), xp.nan)
        for j in range(D):
            s = plane_scores(rows.U, bank[rows.labels, j])
            order = sort_by_block_then_value(s, rows.labels)
            ss = s[order]
            at = rows.starts[:, None] + pos  # first right-side row of each candidate
            ok = eligible & (ss[at] > ss[at - 1])
            # Per node only (batched products over its own sorted rows), so nothing
            # depends on the other nodes of the batch.
            fits = search_rows if search_rows.center is None else search_rows.at_plane(bank[:, j])[0]
            GL, BL, CL, GR, BR, CR = fits.cut_sums(order, pos)
            sse = xp.zeros((K, nb - 1))
            for Gs, Bs, Cs in ((GL, BL, CL), (GR, BR, CR)):
                beta = fits.solve(Gs, Bs)
                sse = sse + Cs - 2 * xp.sum(beta * Bs, axis=(2, 3)) + xp.sum(beta * det_matmul(Gs, beta), axis=(2, 3))
            screen[:, j] = xp.where(ok & xp.isfinite(sse), sse, xp.inf)  # a NaN would win no min and lose its direction
            z_all[:, j] = ss[at]
        flat = screen.reshape(K, -1)
        best_w, best_z = bank[:, 0], xp.full(K, xp.nan)
        best_sse = xp.full(K, xp.inf)
        if search_rows.center is None:
            n_keep = min(self.settings.n_screened, flat.shape[1])
            cand = xp.argsort(flat, axis=1)[:, :n_keep]
        else:
            n_keep = min(self.settings.n_screened, D)
            per_dir = xp.argmin(screen, axis=2)  # (K, D): each direction's best cut
            dirs = xp.argsort(xp.min(screen, axis=2), axis=1)[:, :n_keep]
            cand = dirs * (nb - 1) + xp.take_along_axis(per_dir, dirs, axis=1)
        for t in range(n_keep):
            c = cand[:, t]
            j, i = c // (nb - 1), c % (nb - 1)
            w = bank[xp.arange(K), j]
            z = z_all[xp.arange(K), j, i]
            z = xp.where(xp.isfinite(flat[xp.arange(K), c]), z, xp.nan)
            sse, _ = hard_sse(rows, w, xp.where(xp.isfinite(z), z, xp.inf), minimum)
            better = sse < best_sse
            best_w = xp.where(better[:, None], w, best_w)
            best_z = xp.where(better, z, best_z)
            best_sse = xp.minimum(sse, best_sse)
        return best_w, best_z, best_sse

    def _whitened_soft_refine(self, rows: SplitRows, w0: Array, z0: Array, frame: NodeFrame, progress,
                              minimum: Array | None = None) -> tuple[Array, Array]:  # fmt: skip
        """
        ``_soft_refine`` on each node's whitened points ``v``, for ``soft_coordinates="whitened"``.
        The start plane ``w0^T u = z0`` is ``wv^T v = z0 - w0^T mean`` with ``wv = white^-1 w0``,
        and the found plane ``wv^T v = zv`` is ``(white wv)^T (u - mean) = zv``. Its cut in ``u`` is
        the smallest ``u``-score among the points on the right in ``v``, so the predicate in ``u``
        reproduces the partition the search judged; mapping ``zv`` alone could move a point that
        lies on the plane. A node whose search kept no step keeps the bins search's plane exactly;
        one that moved only its offset (a 1-D node has no other move) keeps the move. On the
        affine proxy the plane feature of ``wv`` in ``v`` is the one the bins search judged in
        ``u``: the node's spread along a unit ``wv`` is 1.
        """
        lab = rows.labels
        wv = det_einsum("kij,kj->ki", frame.evecs.transpose(0, 2, 1), w0) * frame.root
        norm = xp.sqrt(xp.sum(wv**2, axis=1))
        wv0, zv0 = wv / norm[:, None], (z0 - xp.sum(w0 * frame.mean, axis=1)) / norm
        white_rows = copy.copy(rows)  # shares the fit features, the sums' layout and the CPU blocks
        white_rows.U = frame.V
        if rows.center is not None:  # V is centred and whitened by construction
            white_rows.center, white_rows.spread, white_rows.scale = xp.zeros_like(rows.center), None, None
        wv1, zv1, moved = self._soft_refine(white_rows, wv0, zv0, progress, minimum)
        kept = ~moved
        w = unit_rows(det_einsum("kij,kj->ki", frame.white, wv1))
        right = plane_scores(frame.V, wv1[lab]) >= zv1[lab]
        s = plane_scores(rows.U, w[lab])
        z = -reduce_max_1d(xp.where(right, -s, -xp.inf), rows.starts)
        z = xp.where(xp.isfinite(zv1) & xp.isfinite(z), z, xp.nan)
        return xp.where(kept[:, None], w0, w), xp.where(kept, z0, z)

    def _soft_refine(self, rows: SplitRows, w0: Array, z0: Array, progress,
                     minimum: Array | None = None) -> tuple[Array, Array, Array]:  # fmt: skip
        """
        The soft search: polish each bins-search plane by projected gradient descent on the consistent soft
        objective ``J(w, z) = min_B F`` (``J_h`` in the companion) of the children's fits on
        ``rows`` (see ``_search_rows``), with a fixed ridge (0 for
        ``leaf_fit="lstsq"``), a
        fixed gate width ``T = soft_temperature`` times the node's ``std(w^T u)`` along the start plane,
        or its median nearest-neighbour distance (``soft_temperature_scale``; ``h`` in the companion), floored
        weights ``W_R = delta + (1 - 2 delta) sigma(s)``, ``W_L = delta + (1 - 2 delta) sigma(-s)``
        (``W_1`` and ``W_-1``) with ``s = (w^T u - z) / T``,
        and frozen-model Armijo steps. A step is accepted only if its decrease exceeds the
        inner solves' estimated suboptimality ``tr(R^T H^-1 R) / n`` (``R`` from the data
        residual) plus rounding. This is numerically monitored descent, not a certified
        optimum. Each node's termination is counted once: ``soft_gate_saturated`` (gate
        derivative vanished), ``soft_gradient_converged`` (even a first-order step of
        one gate width could not beat the margin), ``soft_line_search_stalled`` (no trial
        qualified otherwise), ``soft_nonfinite`` (objective or gap not finite) or
        ``soft_iteration_limit``. Keep the last feasible accepted plane (both sides at least
        ``minimum`` rows, by default ``minimum_side``), starting with the binned cut, and return
        whether each node kept a step. A child may have fewer than p rows until top-up, so there is
        no hard refit. On the affine proxy the plane feature's length is the node's spread along
        the start plane, held for the whole search so the objective stays one function of ``(w, z)``.

        Nodes stop after very different numbers of steps, so the loop works on the nodes still
        searching: whenever fewer than half of the nodes it holds are active, it keeps only those
        (``SplitRows.subset``), and the CPU's line search narrows to the nodes still waiting for a
        step by the same rule. Halving the nodes each time bounds the number of copies by the logarithm of their number;
        for nodes of one size, the copies of one such sequence (the search's, or one line search's) together hold at
        most the rows it started from.
        """
        s_cfg = self.settings
        delta = s_cfg.soft_weight_floor
        n = rows.counts.astype(xp.float64)
        lab = rows.labels
        ok0 = xp.isfinite(z0)
        w, z = w0.copy(), xp.where(ok0, z0, 0.0)
        eps = float(np.finfo(np.float64).eps)
        s0 = plane_scores(rows.U, w[lab])
        # Centred variance (the raw-moment form cancels to zero or below for a narrow node
        # far from the origin, which made T ~ 1e-151 and the gates hard), floored at the
        # scores' rounding resolution.
        mean = rows.reduce(s0) / n
        var = rows.reduce((s0 - mean[lab]) ** 2) / n
        resolution = 64 * eps * xp.maximum(xp.abs(mean), 1e-300)
        if s_cfg.soft_temperature_scale == "median_nn":
            T = s_cfg.soft_temperature * xp.fmax(median_neighbour_distance(rows), resolution)
        else:
            T = s_cfg.soft_temperature * xp.sqrt(xp.maximum(var, resolution**2))
        active = ok0.copy()
        if rows.spread is not None:
            rows = copy.copy(rows)
            rows.scale = rows.spread_along(w0)

        reasons = ("soft_nonfinite", "soft_gate_saturated", "soft_gradient_converged", "soft_line_search_stalled")
        stops = xp.zeros(len(reasons), dtype=xp.uint64)  # summed on the device, read once at the end
        minimum = xp.broadcast_to(self.minimum_side(rows.counts) if minimum is None else minimum, n.shape)
        last_w, last_z = w0, z0
        fallback, moved = xp.zeros_like(active), xp.zeros_like(active)
        # ``rows`` and the per-node arrays shrink to ``nodes``; ``found`` holds every node's outcome.
        every, nodes = rows, xp.arange(int(n.shape[0]))
        found = (w0.copy(), z0.copy(), fallback.copy(), moved.copy())

        def store() -> None:
            for whole, part in zip(found, (last_w, last_z, fallback, moved), strict=True):
                whole[nodes] = part

        for it in range(s_cfg.soft_iters + 1):
            n_active = int(xp.sum(active))  # the iteration's one host read
            if not n_active:
                break
            if 2 * n_active < int(nodes.shape[0]):
                store()
                on = xp.nonzero(active)[0]
                rows, _ = rows.subset(on)
                nodes, w, z, T, n, minimum, active, last_w, last_z, fallback, moved = (
                    a[on] for a in (nodes, w, z, T, n, minimum, active, last_w, last_z, fallback, moved))  # fmt: skip
                lab = rows.labels
            if it:
                # Both backends leave only nodes that accepted a step active. Allow the
                # optimizer to cross an infeasible region and return to feasibility.
                right = plane_scores(rows.U, w[lab]) >= z[lab]
                count = rows.reduce(right.astype(xp.float64))
                feasible = xp.isfinite(z) & (xp.minimum(count, n - count) >= minimum)
                keep = active & feasible
                moved = moved | keep
                last_w = xp.where(keep[:, None], w, last_w)
                last_z = xp.where(keep, z, last_z)
                fallback = xp.where(active, ~feasible, fallback)
            if it == s_cfg.soft_iters:
                break
            if progress is not None and it % 4 == 3:
                progress()
            obj = soft_objective(rows, w, z, T, delta)
            if IS_CUPY_BACKEND:  # fused step: w, z, active and stops updated in place, no host reads
                soft_step(rows, w, z, obj, T, n, delta, active, stops, 12)
                continue
            J, g_z, gap, sp_sum = obj.J, obj.g_z, obj.gap, obj.sp_sum
            g_w = obj.g_w - xp.sum(obj.g_w * w, axis=1, keepdims=True) * w  # tangent to |w| = 1
            gn2 = xp.sum(g_w**2, axis=1) + g_z**2
            alpha = T / xp.sqrt(xp.maximum(gn2, 1e-300))  # a first trial moves the gate about one width
            margin = gap + 64 * eps * (xp.abs(J) + 1e-300)
            finite = xp.isfinite(J) & xp.isfinite(gap) & xp.isfinite(gn2)
            taken = xp.zeros_like(active)
            tried, trial_rows, trial_obj = xp.arange(int(n.shape[0])), rows, obj
            for _ in range(12):
                waiting = active & finite & ~taken
                n_waiting = int(xp.sum(waiting))
                if not n_waiting:
                    break  # every node has stepped; further halvings could not accept anything
                if 2 * n_waiting < len(tried):
                    tried = xp.nonzero(waiting)[0]
                    trial_rows, at = rows.subset(tried, fits=False)
                    trial_obj = obj.subset(tried, at)
                a, Jt = alpha[tried], J[tried]
                w_t = unit_rows(w[tried] - a[:, None] * g_w[tried])
                z_t = z[tried] - a * g_z[tried]
                Ft = frozen_loss(trial_rows, trial_obj, w_t, z_t, T[tried], delta)
                accept = waiting[tried] & (Ft <= Jt - 1e-4 * a * gn2[tried]) & (Jt - Ft > margin[tried])
                stepped = tried[accept]
                w[stepped], z[stepped], taken[stepped] = w_t[accept], z_t[accept], True
                alpha = alpha * 0.5
            stopped = active & ~taken
            saturated = finite & (sp_sum / n < 1e-6)
            flat = finite & ~saturated & (T * xp.sqrt(gn2) <= margin)
            stops += xp.stack([xp.sum(stopped & ~finite), xp.sum(stopped & saturated), xp.sum(stopped & flat),
                               xp.sum(stopped & finite & ~saturated & ~flat)]).astype(stops.dtype)  # fmt: skip
            active = active & taken
        for name, count in zip(reasons, to_host(stops).tolist(), strict=True):
            self.counters[name] += int(count)
        self.counters["soft_iteration_limit"] += int(xp.sum(active))

        store()
        last_w, last_z, fallback, moved = found
        self.counters["soft_fallback"] += int(xp.sum(fallback))
        # Snap to the first right-side score without changing the selected partition.
        lab = every.labels
        s = plane_scores(every.U, last_w[lab])
        z_h = -reduce_max_1d(xp.where(s >= last_z[lab], -s, -xp.inf), every.starts)
        return last_w, xp.where(ok0, z_h, z0), moved
