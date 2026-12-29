"""Tests for the src/art package: random streams, roots, polytope sampling, cuts and routing."""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import src.engine.work_stealing as ws
from src import to_host, xp
from src.art import (
    PURPOSE_TRAIN,
    PURPOSE_VALIDATION,
    Domain,
    HitAndRunSampler,
    NodePolytopes,
    Roots,
    RoutingTable,
    counter_uniform,
    gap_cuts,
    node_keys,
    plane_scores,
)
from src.components.sampling import ClusterPoints
from src.core.clusters import ClusterBatch, ClusterQueueBuilder
from tests._helpers import host


def test_counter_uniform_is_deterministic_open_and_stream_separated():
    keys = node_keys(3, xp.asarray([0, 0, 1]), xp.asarray([1, 2, 1]))
    assert len(set(to_host(keys).tolist())) == 3
    counter = xp.arange(100_000)
    u = counter_uniform(keys[0], PURPOSE_TRAIN, counter)
    np.testing.assert_array_equal(to_host(u), to_host(counter_uniform(keys[0], PURPOSE_TRAIN, counter)))
    assert float(u.min()) > 0 and float(u.max()) < 1
    assert abs(float(u.mean()) - 0.5) < 5e-3 and abs(float(u.var()) - 1 / 12) < 2e-3
    other = counter_uniform(keys[0], PURPOSE_VALIDATION, counter)
    assert abs(float(xp.corrcoef(u, other)[0, 1])) < 0.02


def test_grid_roots_cover_the_unit_cube_and_assign_faces_upward():
    roots = Roots.build("grid", 2, 6)
    assert roots.n_roots == 6 and int(np.prod(roots.bins)) == 6
    lo, hi = roots.bounds()
    U = xp.asarray(np.random.default_rng(0).random((1000, 2)))
    r = roots.root_of(U)
    assert bool(xp.all((lo[r] <= U) & (hi[r] >= U)))
    # A point on an interior face belongs to the upper cell; the domain's upper face to the last.
    on_face, above = xp.asarray([[0.5, 0.1], [1.0, 1.0]]), xp.asarray([[0.5 + 1e-9, 0.1], [1.0 - 1e-9, 1.0 - 1e-9]])
    np.testing.assert_array_equal(to_host(roots.root_of(on_face)), to_host(roots.root_of(above)))


@pytest.mark.parametrize("kind", ["box", "grid"])
def test_roots_and_plans_work_beyond_numpys_64_dimensions(kind):
    d = 70
    roots = Roots.build(kind, d, 6)
    lo, hi = roots.bounds()
    U = xp.asarray(np.random.default_rng(0).random((400, d)))
    r = roots.root_of(U)
    assert lo.shape == (roots.n_roots, d) and bool(xp.all((lo[r] <= U) & (hi[r] >= U)))
    from src.art import ARTPlan
    from src.config import ARTSettings, TrainingConfig

    cfg = TrainingConfig(algorithm="art", atol=1e-2, domain=(np.zeros(d), np.ones(d)), art=ARTSettings(roots=kind))
    ARTPlan(cfg, d, 1, Domain(np.zeros(d), np.ones(d)), roots)


@pytest.mark.parametrize(
    "d,art,points",
    [
        (40, {}, 800),  # 20 d of the 2050 points of an affine node
        (40, {"sample_multiplier": 10}, 205),  # half of 410 points
        (2, {"sample_multiplier": 10}, 15),  # half of 30: the strategy's own 33 holds
        (40, {"sampling": "convex_combination"}, 0),  # nodes of no fixed size
    ],
)
def test_the_curvature_level_set_grows_with_the_dimension_up_to_half_a_node(d, art, points):
    from src.art import ARTPlan
    from src.config import TrainingConfig

    cfg = TrainingConfig(algorithm="art", atol=1e-2, domain=(np.zeros(d), np.ones(d)), art=art)
    plan = ARTPlan(cfg, d, 1, Domain(np.zeros(d), np.ones(d)), Roots.build("box", d, 1))
    assert plan.splitter.settings()["min_level_set"] == points
    assert cfg.components().split_strategy.settings()["min_level_set"] == 0  # the configuration's own component is untouched


def test_hit_and_run_stays_in_the_polytope_and_is_near_uniform():
    """Lower triangle u0 + u1 <= 1 of the unit square: mean (1/3, 1/3)."""
    domain, roots = Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1)
    w = np.array([1.0, 1.0]) / np.sqrt(2)
    constraints = xp.asarray(np.r_[w, 1 / np.sqrt(2)][None, None, :])
    seeds = xp.asarray([[0.2, 0.2], [0.1, 0.5]])
    geo = NodePolytopes(xp.asarray([0]), xp.asarray([1]), node_keys(0, xp.asarray([0]), xp.asarray([2])), constraints, PURPOSE_TRAIN)
    X = HitAndRunSampler(domain, roots, walk_steps=30).sample(ClusterPoints(seeds, xp.asarray([2]), polytopes=geo), xp.asarray([20_000]))
    assert bool(xp.all(X >= 0)) and bool(xp.all(X <= 1))
    assert float(xp.max(plane_scores(X, xp.asarray(w)[None, :]))) <= 1 / np.sqrt(2) + 1e-12
    np.testing.assert_allclose(to_host(X.mean(axis=0)), [1 / 3, 1 / 3], atol=0.01)


def test_depth_zero_sampling_is_exactly_uniform_in_the_root_cell():
    domain, roots = Domain(np.array([-2.0, 0.0]), np.array([2.0, 1.0])), Roots.build("grid", 2, 2)
    lo, hi = roots.bounds()
    geo = NodePolytopes(xp.asarray([1]), xp.asarray([0]), node_keys(0, xp.asarray([1]), xp.asarray([1])), xp.zeros((1, 0, 3)), PURPOSE_TRAIN)
    X = HitAndRunSampler(domain, roots, 5).sample(ClusterPoints(xp.zeros((0, 2)), xp.asarray([0]), polytopes=geo), xp.asarray([5000]))
    U = domain.normalize(X)
    assert bool(xp.all((lo[1] <= U) & (hi[1] >= U)))


def test_gap_cuts_never_split_tied_scores():
    scores = xp.asarray([0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 5.0, 6.0])
    labels = xp.asarray([0] * 6 + [1] * 2)
    valid, pos, z = gap_cuts(scores, labels, xp.asarray([6, 2]), min_side=1)
    # The median position 3 sits inside the tie at 1.0; the nearest gaps are 1 and 4.
    assert bool(valid[0]) and int(pos[0]) in (1, 4) and float(z[0]) == float(scores[int(pos[0])])
    assert bool(valid[1]) and int(pos[1]) == 1
    valid, _, _ = gap_cuts(xp.asarray([1.0, 1.0, 1.0]), xp.asarray([0, 0, 0]), xp.asarray([3]), min_side=1)
    assert not bool(valid[0])


def _tree():
    """Root (box) split at u0 = 0.5; its right child split at u1 = 0.25."""
    domain, roots = Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1)
    return domain, roots, {
        "leaf_root": [0, 0, 0], "leaf_locational_code": [2, 6, 7], "split_root": [0, 0], "split_locational_code": [1, 3],
        "normal": np.array([[1.0, 0.0], [0.0, 1.0]]), "offset": np.array([0.5, 0.25]),
    }


def test_routing_follows_the_stored_predicates():
    domain, roots, tree = _tree()
    table = RoutingTable.build(domain, roots, **tree)
    leaf, outside = table.route(xp.asarray([[0.1, 0.9], [0.7, 0.1], [0.7, 0.9], [0.5, 0.25], [1.5, 0.9]]))
    np.testing.assert_array_equal(to_host(leaf), [0, 1, 2, 2, 2])  # boundary goes right
    np.testing.assert_array_equal(to_host(outside), [False, False, False, False, True])
    again = RoutingTable.from_arrays(table.arrays())
    np.testing.assert_array_equal(to_host(again.route(xp.asarray([[0.7, 0.1]]))[0]), [1])


@pytest.mark.parametrize("broken", ["missing_child", "duplicate", "orphan"])
def test_routing_table_rejects_inconsistent_trees(broken):
    domain, roots, tree = _tree()
    if broken == "missing_child":
        tree["leaf_root"], tree["leaf_locational_code"] = [0, 0], [2, 6]
    elif broken == "duplicate":
        tree["leaf_root"], tree["leaf_locational_code"] = [0, 0, 0, 0], [2, 6, 7, 7]
    else:
        tree["leaf_root"], tree["leaf_locational_code"] = [0, 0, 0, 0], [2, 6, 7, 9]
    with pytest.raises(ValueError):
        RoutingTable.build(domain, roots, **tree)


def test_builder_pads_constraints_and_split_select_keep_art_columns():
    builder = ClusterQueueBuilder(2, 1, False, capacity_pts=1, capacity_clusters=1, constraint_rows=2)
    builder.append(
        np.ones((3, 2)), np.ones((3, 1)), None, np.array([1, 2]), depth=np.array([1, 1]),
        root=np.array([0, 0]), locational_code=np.array([2, 3]), constraints=np.full((2, 1, 3), 7.0),
    )  # fmt: skip
    batch = builder.build()
    assert batch.constraints.shape == (2, 2, 3) and np.all(batch.constraints[:, 1] == 0)
    head, tail = batch.split(1)
    np.testing.assert_array_equal(tail.locational_code, [3])
    np.testing.assert_array_equal(batch.select(np.array([False, True])).root, [0])
    with pytest.raises(ValueError, match="ART builder"):
        builder.append(np.ones((1, 2)), np.ones((1, 1)), None, np.array([1]))


class _Wire:
    """Records point-to-point traffic between two in-process ends."""

    def __init__(self):
        self.objects, self.buffers = {}, defaultdict(list)

    def send(self, obj, dest, tag):
        self.objects[tag] = obj

    def Send(self, buf, dest, tag):  # noqa: N802
        self.buffers[tag].append(np.array(buf))

    def recv(self, source, tag):
        return self.objects[tag]

    def Recv(self, buf, source, tag):  # noqa: N802
        buf[...] = self.buffers[tag].pop(0)


def test_wire_format_round_trips_art_columns_on_table_offsets():
    rng = np.random.default_rng(0)
    batch = ClusterBatch(
        rng.random((5, 2)), rng.random((5, 1)), None, np.array([2, 3]), np.array([3, 3]),
        root=np.array([1, 4]), locational_code=np.array([9, 12]), constraints=rng.random((2, 3, 3)),
    )  # fmt: skip
    wire = _Wire()
    ws.send_clusters(wire, batch, dest=1, tag=500)
    assert sorted(wire.buffers) == [501, 502, 504, 505, 506, 507, 508]  # no G: 503 unused
    got = ws.recv_clusters(wire, 0, 2, 1, tag=500)
    for name, value in batch.columns().items():
        np.testing.assert_array_equal(got.columns()[name], value)
    wire.objects[500]["version"] = ws.WIRE_FORMAT_VERSION + 1
    with pytest.raises(RuntimeError, match=f"format {ws.WIRE_FORMAT_VERSION + 1}"):
        ws.recv_clusters(wire, 0, 2, 1, tag=500)


def test_batched_grams_match_direct_sums_and_ignore_other_nodes():
    """Grams are per-node batched products, equal to the direct sums and bitwise batch-independent."""
    from src.art import SplitRows

    rng = np.random.default_rng(0)
    counts = [7, 5, 7, 9]  # two nodes share a count group, two are alone in theirs
    U = xp.asarray(rng.random((sum(counts), 3)))
    Y = xp.asarray(rng.standard_normal((sum(counts), 2)))
    Phi = xp.concatenate([U, xp.ones((sum(counts), 1))], axis=1)
    labels = xp.asarray(np.repeat(np.arange(4), counts))
    rows = SplitRows(U, Y, Phi, labels, xp.asarray(counts))
    w = xp.asarray(rng.random(sum(counts)))
    G, B = rows.gram(w)
    P, Yh, Wh, lab = host(Phi), host(Y), host(w), host(labels)
    for k in range(4):
        m = lab == k
        np.testing.assert_allclose(host(G[k]), (P[m] * Wh[m, None]).T @ P[m], rtol=1e-13)
        np.testing.assert_allclose(host(B[k]), (P[m] * Wh[m, None]).T @ Yh[m], rtol=1e-13)
    # The last node alone gives bitwise the same Gram as inside the batch.
    m = lab == 3
    alone = SplitRows(U[m], Y[m], Phi[m], xp.zeros(9, dtype=xp.int64), xp.asarray([9]))
    np.testing.assert_array_equal(host(alone.gram(w[m])[0][0]), host(G[3]))


def _rows(rng, n=60, d=2):
    from src.art import SplitRows

    U = xp.asarray(rng.random((n, d)))
    Y = xp.asarray(np.where(host(U)[:, :1] > 0.4, 1.0, -1.0) + 0.1 * rng.standard_normal((n, 1)))
    Phi = xp.concatenate([U, xp.ones((n, 1))], axis=1)
    return SplitRows(U, Y, Phi, xp.zeros(n, dtype=xp.int64), xp.asarray([n]))


def test_soft_objective_gradient_matches_finite_differences():
    """The envelope-theorem gradient of J = min_B F, checked against central differences."""
    from src.art import soft_objective

    rows = _rows(np.random.default_rng(1))
    w, z, T = xp.asarray([[0.8, 0.6]]), xp.asarray([0.45]), xp.asarray([0.08])
    _, g_w, g_z, *_ = soft_objective(rows, w, z, T, 1e-3)
    h = 1e-6
    fd = []
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        e = xp.asarray(e)
        Jp = soft_objective(rows, w + e[None, :2], z + e[2], T, 1e-3)[0]
        Jm = soft_objective(rows, w - e[None, :2], z - e[2], T, 1e-3)[0]
        fd.append(float((Jp - Jm)[0]) / (2 * h))
    np.testing.assert_allclose([*host(g_w)[0], float(host(g_z)[0])], fd, rtol=1e-5, atol=1e-9)


def _plane_feature_rows(rng, n=80):
    """One node with a crease across ``u_0 = 0.4`` and a bowl along ``u_1``, its fits seeing the plane feature."""
    from src.art import SplitRows

    U = xp.asarray(rng.random((n, 2)))
    Uh = host(U)
    Y = xp.asarray((np.abs(Uh[:, 0] - 0.4) + 0.5 * Uh[:, 1] ** 2 + 0.05 * rng.standard_normal(n))[:, None])
    Phi = xp.concatenate([U, xp.ones((n, 1))], axis=1)
    return SplitRows(U, Y, Phi, xp.zeros(n, dtype=xp.int64), xp.asarray([n]), center=xp.mean(U, axis=0)[None, :])


def test_plane_feature_objective_gradient_matches_finite_differences():
    """With the plane feature, the envelope gradient carries the feature's own derivative too."""
    from src.art import soft_objective

    rows = _plane_feature_rows(np.random.default_rng(1))
    w, z, T = xp.asarray([[0.8, 0.6]]), xp.asarray([0.45]), xp.asarray([0.08])
    _, g_w, g_z, *_ = soft_objective(rows, w, z, T, 1e-3)
    h = 1e-6
    fd = []
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        e = xp.asarray(e)
        Jp = soft_objective(rows, w + e[None, :2], z + e[2], T, 1e-3).J
        Jm = soft_objective(rows, w - e[None, :2], z - e[2], T, 1e-3).J
        fd.append(float((Jp - Jm)[0]) / (2 * h))
    np.testing.assert_allclose([*host(g_w)[0], float(host(g_z)[0])], fd, rtol=1e-5, atol=1e-9)
    frozen, _, _ = rows.at_plane(w)  # the same features held fixed: the gate derivative alone differs
    frozen.center = None
    g_fixed = soft_objective(frozen, w, z, T, 1e-3).g_w
    assert float(xp.max(xp.abs(g_fixed - g_w))) > 1e-3 * float(xp.max(xp.abs(g_w)))


def test_frozen_loss_moves_the_plane_feature_with_the_childrens_coefficients_held():
    """At a trial plane, the frozen loss is the soft loss of the start plane's coefficients on the trial's features and gates."""
    from src.art import frozen_loss, soft_objective
    from src.art.split_search import soft_gates
    from src.numerics import det_einsum

    rows = _plane_feature_rows(np.random.default_rng(2))
    w, z, T, delta = xp.asarray([[0.8, 0.6]]), xp.asarray([0.45]), xp.asarray([0.08]), 1e-3
    obj = soft_objective(rows, w, z, T, delta)
    np.testing.assert_allclose(host(frozen_loss(rows, obj, w, z, T, delta)), host(obj.J), rtol=1e-12)
    w_t, z_t = xp.asarray([[0.6, 0.8]]), xp.asarray([0.5])
    start, _, _ = rows.at_plane(w)
    trial, _, _ = rows.at_plane(w_t)
    WL, WR, _ = soft_gates(start, w, z, T, delta)
    WLt, WRt, _ = soft_gates(trial, w_t, z_t, T, delta)
    F = 0.0
    for W, Wt in ((WL, WLt), (WR, WRt)):
        beta = start.solve(*start.gram(W))
        E = trial.Y - det_einsum("np,npf->nf", trial.Phi, beta[trial.labels])
        F = F + trial.reduce(Wt * xp.sum(E**2, axis=1)) + start.lam * xp.sum(beta**2)
    np.testing.assert_allclose(host(frozen_loss(rows, obj, w_t, z_t, T, delta)), host(F / 80), rtol=1e-10)


def test_sigmoid_is_stable_at_extreme_arguments():
    from src.art import sigmoid

    s = xp.asarray([-1e4, -40.0, 0.0, 40.0, 1e4])
    out = host(sigmoid(s))
    assert np.all(np.isfinite(out)) and out[2] == 0.5 and out[0] == 0.0 and out[-1] == 1.0
    np.testing.assert_allclose(out + host(sigmoid(-s)), 1.0)


def test_soft_refinement_finds_the_step_across_the_other_axis():
    from src.art import ARTPlan, hard_sse
    from src.config import TrainingConfig

    cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0, 0], [1, 1]),
                         art={"sample_multiplier": 10, "split_search": "soft"})  # fmt: skip
    plan = ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
    rows = _rows(np.random.default_rng(2))
    w0, z0 = xp.asarray([[0.0, 1.0]]), xp.asarray([0.5])  # a poor incumbent: the wrong axis
    sse0, _ = hard_sse(rows, w0, z0, plan.n_coefficients)
    w, z, _ = plan._soft_refine(rows, w0, z0, None)
    sse, ok = hard_sse(rows, w, z, plan.n_coefficients)
    assert bool(ok[0]) and float(sse[0]) <= float(sse0[0])
    reasons = ("soft_gradient_converged", "soft_line_search_stalled", "soft_gate_saturated",
               "soft_nonfinite", "soft_iteration_limit")  # fmt: skip
    assert sum(plan.counters[r] for r in reasons) == 1  # one termination reason per refined node


@pytest.mark.parametrize("fraction,points,steps,expected,fallback,minimum", [
    (0.05, 1, 0, 5, 0, None),  # no steps
    (0.05, 1, 2, 1, 0, None),  # fewer than p points, still feasible
    (0.05, 1, 3, 1, 1, None),  # an empty child, recover step two
    (0.11, 1, 2, 3, 1, None),  # ceil(1.1) = 2, recover step one
    (0.05, 4, 2, 5, 1, None),  # only the initial plane qualifies
    (0.11, 1, 5, 3, 0, None),  # leave and re-enter feasibility
    (0.05, 1, 2, 3, 1, 3),  # the affine proxy's floor of p rows per side, recover step one
])
def test_last_feasible_soft_step(monkeypatch, fraction, points, steps, expected, fallback, minimum):
    """Force accepted offsets 0.7, 0.9, 1.1, 0.9, 0.7 through the real line search."""
    from src.art import ARTPlan
    from src.config import TrainingConfig

    rows = _rows(np.random.default_rng(1), n=10)
    rows.U[:, 0] = (xp.arange(10) + 0.5) / 10
    cfg = TrainingConfig(atol=0.01, algorithm="art", domain=([0, 0], [1, 1]),
                         art=dict(soft_iters=steps, soft_temperature=0.2 / np.std(host(rows.U[:, 0])),
                                  min_side_points=points, min_side_fraction=fraction))
    plan = ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
    directions = iter([-1., -1., -1., 1., 1.])

    def objective(rows, w, z, *args):
        """Zero frozen residuals let each first trial pass."""
        from src.art import SoftObjective

        r = xp.zeros(len(rows.U))
        return SoftObjective(xp.ones(1), xp.zeros_like(w), xp.array([next(directions)]), r, r, xp.zeros(1),
                             xp.zeros(1), xp.ones(1))  # fmt: skip

    monkeypatch.setattr("src.art.plan.soft_objective", objective)
    floor = None if minimum is None else xp.asarray([minimum])
    w, z, _ = plan._soft_refine(rows, xp.asarray([[1., 0.]]), xp.asarray([0.55]), None, floor)
    assert int(xp.sum(plane_scores(rows.U, w) >= z)) == expected
    assert plan.counters["soft_fallback"] == fallback


@pytest.mark.parametrize("options", [{"min_side_fraction": -.1}, {"min_side_fraction": .5},
                                     {"min_side_points": 0}, {"min_side_points": 1.5}])
def test_invalid_minimum_child_sizes(options):
    from src.config import ARTSettings

    with pytest.raises(ValueError, match="min_side"):
        ARTSettings(**options)


def test_bin_count_uses_actual_rows_and_leaf_degree(monkeypatch):
    """A quadratic with six coefficients needs six rows even with an affine search."""
    from src.art import ARTPlan, SplitRows
    from src.config import TrainingConfig

    cfg = TrainingConfig(atol=.01, algorithm="art", domain=([0, 0], [1, 1]), local_model="quadratic_lsq",
                         art=dict(n_bins=16, affine_search_from=1))
    plan = ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
    rows = _rows(np.random.default_rng(4), n=80)
    rows = SplitRows(rows.U, rows.Y, plan.model.features(rows.U),
                     xp.asarray(np.repeat(np.arange(2), [60, 20])), xp.array([60, 20]))
    cut_sums = SplitRows.cut_sums

    def checked(self, order, pos):
        """Ten bins on 60 points and three bins on 20 points in the same batch."""
        np.testing.assert_array_equal(host(pos[0]), np.arange(6, 60, 6))
        np.testing.assert_array_equal(np.unique(host(pos[1])), [7, 13])
        return cut_sums(self, order, pos)

    monkeypatch.setattr(SplitRows, "cut_sums", checked)
    _, z, _ = plan._bins_search(rows, xp.asarray([[[1., 0.]], [[1., 0.]]]), plan._search_rows(rows, plan._node_frame(rows)))
    assert bool(xp.all(xp.isfinite(z)))


def test_split_search_uses_affine_fits_from_affine_search_from_coefficients():
    """Quadratic leaves at d = 3 have 10 coefficients: affine search rows on whitened points from a threshold of 10, the leaf's below it."""
    from src.art import ARTPlan
    from src.config import TrainingConfig

    rows, _, _, _ = _split_rows(np.random.default_rng(4), d=3)
    for start, p_search in ((10, 4), (11, 10), (None, 10)):
        cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0] * 3, [1] * 3), local_model="quadratic_lsq",
                             art={"sample_multiplier": 10, "affine_search_from": start})  # fmt: skip
        plan = ARTPlan(cfg, 3, 2, Domain(np.zeros(3), np.ones(3)), Roots.build("box", 3, 1))
        quad = rows.__class__(rows.U, rows.Y, plan.model.features(rows.U), rows.labels, rows.counts)
        frame = plan._node_frame(quad)
        search = plan._search_rows(quad, frame)
        assert search.Phi.shape[1] == p_search
        assert search is quad or (np.array_equal(host(search.Phi[:, :3]), host(frame.V)) and bool(xp.all(search.Phi[:, 3] == 1)))
    with pytest.raises(ValueError, match="affine_search_from"):
        TrainingConfig(algorithm="art", domain=([0], [1]), art={"affine_search_from": 0})


def _quadratic_plan(d=3, **art):
    from src.art import ARTPlan
    from src.config import TrainingConfig

    cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0] * d, [1] * d), local_model="quadratic_lsq",
                         art={"sample_multiplier": 10, "affine_search_from": 1, **art})  # fmt: skip
    return ARTPlan(cfg, d, 2, Domain(np.zeros(d), np.ones(d)), Roots.build("box", d, 1))


def test_affine_proxy_screens_the_residual_of_the_nodes_leaf_fit_which_leaves_the_leaf_models_sse_unchanged():
    """The residual is orthogonal to every quadratic feature, a pure quadratic leaves none, and any cut's hard SSE is the same."""
    from src.art import hard_sse

    rows, w, z, _ = _split_rows(np.random.default_rng(5), d=3)
    plan = _quadratic_plan()
    quad = rows.__class__(rows.U, rows.Y, plan.model.features(rows.U), rows.labels, rows.counts, ridge=0.0)
    search = plan._search_rows(quad, plan._node_frame(quad))
    assert search.Phi.shape[1] == 4
    np.testing.assert_allclose(host(quad.cross(quad.Phi, search.Y)), 0, atol=1e-9)
    on_residual = quad.__class__(quad.U, search.Y, quad.Phi, quad.labels, quad.counts, ridge=0.0)
    np.testing.assert_allclose(host(hard_sse(on_residual, w, z, 10)[0]), host(hard_sse(quad, w, z, 10)[0]), rtol=1e-9)
    U = host(rows.U)
    bowl = quad.__class__(quad.U, xp.asarray(np.stack([1 + U[:, 0] ** 2 - U[:, 1] * U[:, 2], U[:, 1]], axis=1)),
                          quad.Phi, quad.labels, quad.counts, ridge=0.0)  # fmt: skip
    np.testing.assert_allclose(host(plan._search_rows(bowl, plan._node_frame(bowl)).Y), 0, atol=1e-10)


def test_affine_proxy_screen_sends_one_cut_per_direction_to_the_leaf_models_check(monkeypatch):
    """Without the proxy, the three best cuts all lie on the step's axis; with it, three directions are judged."""
    import src.art.plan as plan_module

    rng = np.random.default_rng(6)
    n, d = 400, 2
    U = rng.random((n, d))
    Y = np.where(U[:, :1] > 0.4, 1.0, -1.0) + 0.01 * rng.standard_normal((n, 1))
    plan = _quadratic_plan(d=d, n_screened=3)
    from src.art import SplitRows

    quad = SplitRows(xp.asarray(U), xp.asarray(Y), plan.model.features(xp.asarray(U)), xp.zeros(n, dtype=xp.int64),
                     xp.asarray([n]))  # fmt: skip
    bank = xp.asarray([[[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [0.8, -0.6]]])
    judged = []
    real = plan_module.hard_sse

    def recorded(rows, w, z, minimum):
        judged.append(tuple(np.round(host(w)[0], 6)))
        return real(rows, w, z, minimum)

    monkeypatch.setattr(plan_module, "hard_sse", recorded)
    w, _, sse = plan._bins_search(quad, bank, plan._search_rows(quad, plan._node_frame(quad)))
    assert len(set(judged)) == 3 and judged[0] == (1.0, 0.0)
    np.testing.assert_array_equal(host(w)[0], [1.0, 0.0])
    judged.clear()
    plan._bins_search(quad, bank, quad)
    assert set(judged) == {(1.0, 0.0)}


def test_energy_direction_is_the_quartic_ridges_normal_which_the_residuals_moments_cannot_see():
    """
    The residual of (a^T u)^4 after the node's quadratic fit has no slope and no pHd matrix, but its energy
    grows along a; points spread evenly in angle (a ball), since a box's corners tilt the direction.
    """
    rng = np.random.default_rng(7)
    n, d = 2000, 3
    a = np.array([0.36, 0.48, 0.8])
    g = rng.standard_normal((n, d))
    U = 0.5 + 0.4 * g / np.linalg.norm(g, axis=1)[:, None] * rng.random((n, 1)) ** (1 / d)
    Y = np.stack([(U - 0.5) @ a, 0.5 * (U[:, 1] - 0.5)], axis=1) ** np.array([4, 2])
    plan = _quadratic_plan(d=d, moment_directions=False)
    from src.art import SplitRows

    quad = SplitRows(xp.asarray(U), xp.asarray(Y), plan.model.features(xp.asarray(U)), xp.zeros(n, dtype=xp.int64),
                     xp.asarray([n]), ridge=0.0)  # fmt: skip
    frame = plan._node_frame(quad)
    search = plan._search_rows(quad, frame)
    V, R = host(frame.V), host(search.Y)
    np.testing.assert_allclose(V.T @ R / n, 0, atol=1e-10)  # no slope
    np.testing.assert_allclose(np.einsum("ni,nj,n->ij", V, V, R[:, 0]) / n, 0, atol=1e-10)  # no pHd matrix
    t = host(plan._energy_direction(search, frame))[0]
    assert abs(t @ a) > 0.99
    lead = xp.asarray([[1.0, 0.0, 0.0]])
    eye = xp.asarray(np.eye(3)[None])
    bank = plan._direction_bank(quad, lead, eye, eye, xp.ones(3), xp.zeros(1, dtype=xp.uint64), frame, search)
    assert bank.shape == (1, plan.settings.n_directions + 1, 3)
    np.testing.assert_array_equal(host(bank[0, -1]), t)


def test_drift_check_flags_short_chains_from_packed_seeds_and_extension_clears_it():
    """Seeds packed in one corner of a node: 2 steps cannot spread them; doubling chains do."""
    domain, roots = Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1)
    constraints = xp.asarray(np.r_[1.0, 0.0, 1.0][None, None, :])  # u0 <= 1: the whole square
    seeds = xp.asarray(np.full((5, 2), 0.01) + 0.001 * np.arange(5)[:, None])
    keys = node_keys(0, xp.asarray([0]), xp.asarray([2]))

    def run(max_steps):
        geo = NodePolytopes(xp.asarray([0]), xp.asarray([1]), keys, constraints, PURPOSE_TRAIN)
        X = HitAndRunSampler(domain, roots, walk_steps=2, max_walk_steps=max_steps).sample(
            ClusterPoints(seeds, xp.asarray([5]), polytopes=geo), xp.asarray([400])
        )
        return X, bool(geo.insufficient[0])

    _, flagged = run(2)
    assert flagged
    X, flagged = run(64)
    assert not flagged
    np.testing.assert_allclose(host(X.mean(axis=0)), [0.5, 0.5], atol=0.05)


def test_paired_uniforms_are_open_uniform_and_uncorrelated():
    """One hash gives two uniforms (high and low 32 bits): both uniform, independent of each other."""
    from src.art import counter_uniform_pairs

    keys = node_keys(1, xp.asarray([0]), xp.asarray([5]))
    u = host(counter_uniform_pairs(keys[0], PURPOSE_TRAIN, xp.arange(100_000)))
    assert u.shape == (100_000, 2) and u.min() > 0 and u.max() < 1
    np.testing.assert_allclose(u.mean(axis=0), 0.5, atol=5e-3)
    np.testing.assert_allclose(u.var(axis=0), 1 / 12, atol=2e-3)
    assert abs(np.corrcoef(u[:, 0], u[:, 1])[0, 1]) < 0.02
    np.testing.assert_array_equal(u, host(counter_uniform_pairs(keys[0], PURPOSE_TRAIN, xp.arange(100_000))))


def _walk(roots, seeds, n_new, d, max_steps=64, walk_steps=8):
    """Hit-and-run in the whole unit cube (one redundant cut u0 <= 1), seeded at ``seeds``."""
    domain = Domain(np.zeros(d), np.ones(d))
    constraints = xp.asarray(np.r_[1.0, np.zeros(d - 1), 1.0][None, None, :])
    geo = NodePolytopes(xp.asarray([0]), xp.asarray([2]), node_keys(0, xp.asarray([0]), xp.asarray([2])), constraints, PURPOSE_TRAIN)
    X = HitAndRunSampler(domain, roots, walk_steps=walk_steps, max_walk_steps=max_steps).sample(
        ClusterPoints(xp.asarray(seeds), xp.asarray([len(seeds)]), polytopes=geo), xp.asarray([n_new])
    )
    return host(X), bool(geo.insufficient[0])


def test_a_one_centre_voronoi_root_walks_exactly_like_the_box():
    """The cell's own centre gives no bisector, so the walk sees only the box and the cut."""
    seeds = np.random.default_rng(0).random((4, 2)) * 0.5
    box, flag_box = _walk(Roots.build("box", 2, 1), seeds, 300, 2)
    vor, flag_vor = _walk(Roots.build("voronoi", 2, 1, centres=np.array([[0.3, 0.6]])), seeds, 300, 2)
    np.testing.assert_array_equal(vor, box)
    assert flag_vor == flag_box


def test_duplicate_voronoi_centres_are_dropped_keeping_the_first():
    roots = Roots.build("voronoi", 2, 3, centres=np.array([[0.2, 0.2], [0.8, 0.8], [0.2, 0.2]]))
    np.testing.assert_array_equal(roots.centres, [[0.2, 0.2], [0.8, 0.8]])


def test_chains_stuck_in_a_20d_corner_are_recovered_or_flagged():
    """From the corner nearly every random chord has zero length; coordinate moves get out."""
    d, corner = 20, np.zeros((5, 20))
    X, flagged = _walk(Roots.build("box", d, 1), corner, 400, d, max_steps=16)
    assert flagged and np.any(X == 0.0)  # a budget shorter than one sweep leaves face points: reported
    for budget in (64, 4096):  # in a box one full coordinate sweep is already exact
        X, flagged = _walk(Roots.build("box", d, 1), corner, 400, d, max_steps=budget)
        assert not flagged and not np.any(X == 0.0) and np.all((X >= 0) & (X <= 1))
        np.testing.assert_allclose(X.mean(axis=0), 0.5, atol=0.06)


@pytest.mark.parametrize("seed", range(8))
def test_no_endpoint_is_left_on_a_corner_without_a_flag(seed):
    """A minority of unmoved chains (34% expected at d = 4, 8 steps) is recovered too, or the node flagged."""
    d = 4
    domain = Domain(np.zeros(d), np.ones(d))
    constraints = xp.asarray(np.r_[1.0, np.zeros(d - 1), 1.0][None, None, :])
    geo = NodePolytopes(xp.asarray([0]), xp.asarray([2]), node_keys(seed, xp.asarray([0]), xp.asarray([2])), constraints, PURPOSE_TRAIN)
    X = host(HitAndRunSampler(domain, Roots.build("box", d, 1), walk_steps=8, max_walk_steps=8).sample(
        ClusterPoints(xp.zeros((3, d)), xp.asarray([3]), polytopes=geo), xp.asarray([20])
    ))  # fmt: skip
    assert bool(geo.insufficient[0]) or not np.any(X == 0.0)  # no corner and no face points either


@pytest.mark.parametrize("ancestor_cut", [False, True])
def test_corner_recovery_leaves_no_point_on_a_face_of_the_cell(ancestor_cut):
    """4-D corner seeds, 8 steps: random-axis recovery left 7 of 20 points on a coordinate face, unflagged."""
    d = 4
    cut = [1.0, 0.0, 0.0, 0.0, 0.5 if ancestor_cut else 1.0]  # u0 <= 0.5 is a real ancestor cut
    geo = NodePolytopes(xp.asarray([0]), xp.asarray([2]), node_keys(0, xp.asarray([0]), xp.asarray([2])),
                        xp.asarray(np.array(cut)[None, None, :]), PURPOSE_TRAIN)  # fmt: skip
    X = host(HitAndRunSampler(Domain(np.zeros(d), np.ones(d)), Roots.build("box", d, 1), walk_steps=8, max_walk_steps=8).sample(
        ClusterPoints(xp.zeros((3, d)), xp.asarray([3]), polytopes=geo), xp.asarray([20])
    ))  # fmt: skip
    assert bool(geo.insufficient[0]) or not np.any(X == 0.0)


def test_drift_is_measured_on_the_diagnosed_chains_only():
    """Four recovered chains crossing the domain must not be averaged away by 96 fixed rows."""
    sampler = HitAndRunSampler(Domain(np.zeros(1), np.ones(1)), Roots.build("box", 1, 1), walk_steps=2)
    mid = np.r_[np.linspace(0.1, 0.100001, 4), np.linspace(0.1, 0.9, 96)][:, None]
    end = mid.copy()
    end[:4] += 0.8
    walk = xp.asarray(np.arange(100) < 4)
    assert bool(sampler._drifting(xp.asarray(mid), xp.asarray(end), xp.zeros(100, dtype=xp.int64), walk, xp.asarray([100]))[0])


@pytest.mark.parametrize("separation", [1e-6, 1e-8, 1e-10, 1e-12])
def test_close_voronoi_centres_route_in_cell_samples_to_their_own_root_in_2d(separation):
    """A shared tangential distance absorbed the normal difference in |u - c|^2: 21 of 200 misrouted at 1e-8."""
    from fractions import Fraction

    C = np.array([[0.695 - separation, 0.5], [0.695, 0.5], [0.695 + separation, 0.5]])
    roots = Roots.build("voronoi", 2, 3, C)
    seed = np.array([[0.695, 0.9]])
    assert int(host(roots.root_of(xp.asarray(seed)))[0]) == 1
    geo = NodePolytopes(xp.asarray([1]), xp.asarray([0]), node_keys(2, xp.asarray([1]), xp.asarray([1])), xp.zeros((1, 0, 3)), PURPOSE_TRAIN)
    P = host(HitAndRunSampler(Domain(np.zeros(2), np.ones(2)), roots, walk_steps=8, max_walk_steps=32).sample(
        ClusterPoints(xp.asarray(seed), xp.asarray([1]), polytopes=geo), xp.asarray([200])
    ))  # fmt: skip
    exact = [int(np.argmin([sum((Fraction(float(p[k])) - Fraction(float(c[k]))) ** 2 for k in range(2)) for c in C])) for p in P]
    assert exact == [1] * 200  # every sample is truly in the middle cell (exact rational arithmetic)
    np.testing.assert_array_equal(host(roots.root_of(xp.asarray(P))), exact)
    table = RoutingTable.build(Domain(np.zeros(2), np.ones(2)), roots, leaf_root=[0, 1, 2], leaf_locational_code=[1, 1, 1],
                               split_root=[], split_locational_code=[], normal=np.zeros((0, 2)), offset=np.zeros(0))  # fmt: skip
    np.testing.assert_array_equal(host(table.route(xp.asarray(P))[0]), exact)


def test_root_counts_that_overflow_the_index_type_are_rejected():
    domain = Domain(np.zeros(2), np.ones(2))
    roots = Roots(np.array([2**62 + 1, 4], dtype=np.int64))
    with pytest.raises(ValueError, match="outnumber"):
        RoutingTable.build(domain, roots, leaf_root=[0, 1, 2, 3], leaf_locational_code=[1] * 4,
                           split_root=[], split_locational_code=[], normal=np.zeros((0, 2)), offset=np.zeros(0))  # fmt: skip


@pytest.mark.parametrize("separation", [1e-6, 1e-8, 1e-10, 1e-12])
def test_close_voronoi_centres_keep_every_sample_in_its_own_thin_cell(separation):
    """Bisectors from centre differences: expanding them cancelled and put every sample in a neighbour's cell."""
    base = 0.695
    roots = Roots.build("voronoi", 1, 3, np.array([[base - separation], [base], [base + separation]]))
    geo = NodePolytopes(xp.asarray([1]), xp.asarray([0]), node_keys(2, xp.asarray([1]), xp.asarray([1])), xp.zeros((1, 0, 2)), PURPOSE_TRAIN)
    sampler = HitAndRunSampler(Domain(np.zeros(1), np.ones(1)), roots, walk_steps=8, max_walk_steps=32)
    P = sampler.sample(ClusterPoints(xp.asarray([[base]]), xp.asarray([1]), polytopes=geo), xp.asarray([200]))
    assert np.all(host(roots.root_of(P)) == 1) and not bool(geo.insufficient[0])
    np.testing.assert_allclose([host(P).min() - base, host(P).max() - base], [-separation / 2, separation / 2], rtol=0.05)


def test_narrow_score_clouds_far_from_the_origin_keep_a_resolved_temperature():
    """Translating a node far from the origin must not collapse the soft search's gate temperature (raw moments cancelled)."""
    from src.art import ARTPlan, SplitRows
    from src.config import TrainingConfig

    cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0, 0], [1, 1]),
                         art={"split_search": "soft", "soft_iters": 1})  # fmt: skip
    plan = ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
    n = 200
    U = np.c_[0.9 + 1e-8 * np.linspace(-1, 1, n), np.random.default_rng(0).random(n)]
    Y = np.where(U[:, :1] > 0.9 + 2e-9, 1.0, -1.0)
    rows = SplitRows(xp.asarray(U), xp.asarray(Y), xp.asarray(np.c_[U, np.ones(n)]), xp.zeros(n, dtype=xp.int64), xp.asarray([n]))
    plan._soft_refine(rows, xp.asarray([[1.0, 0.0]]), xp.asarray([0.9]), None)
    assert plan.counters["soft_gate_saturated"] == 0


def test_drift_ignores_rounding_sized_shifts_of_a_narrow_node():
    domain, roots = Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1)
    sampler = HitAndRunSampler(domain, roots, walk_steps=2)
    U = xp.asarray(0.9 + 1e-8 * np.random.default_rng(0).random((20, 2)))
    labels, walk = xp.zeros(20, dtype=xp.int64), xp.ones(20, dtype=bool)
    assert not bool(sampler._drifting(U, U + 1e-12, labels, walk, xp.asarray([20]))[0])
    assert bool(sampler._drifting(U, U + 1e-8, labels, walk, xp.asarray([20]))[0])


def test_bins_search_skips_nodes_too_small_to_split_beside_valid_ones():
    """A sparse node (fewer than 2 * min_side points, as convex-combination sampling can produce) gets no candidate and no cross-node read."""
    from src.art import ARTPlan, SplitRows
    from src.config import TrainingConfig

    cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0, 0], [1, 1]), art={"split_search": "bins"})
    plan = ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
    big = _rows(np.random.default_rng(3))
    n_small = 2 * plan.n_coefficients - 1
    U = xp.concatenate([big.U, xp.asarray(np.random.default_rng(4).random((n_small, 2)))])
    Y = xp.concatenate([big.Y, xp.ones((n_small, 1))])
    Phi = xp.concatenate([U, xp.ones((U.shape[0], 1))], axis=1)
    labels = xp.asarray(np.r_[np.zeros(60), np.ones(n_small)].astype(np.int64))
    rows = SplitRows(U, Y, Phi, labels, xp.asarray([60, n_small]))
    bank = xp.asarray(np.broadcast_to(np.eye(2), (2, 2, 2)).copy())
    _, z, sse = plan._bins_search(rows, bank, rows)
    assert np.isfinite(host(z)[0]) and np.isfinite(host(sse)[0])
    assert np.isnan(host(z)[1]) and np.isinf(host(sse)[1])
    alone = SplitRows(big.U, big.Y, big.Phi, big.labels, big.counts)
    _, z_alone, _ = plan._bins_search(alone, bank[:1], alone)
    assert float(host(z_alone)[0]) == float(host(z)[0])


def test_a_62_level_skinny_tree_with_many_roots_routes_to_its_deepest_leaf():
    """Child indices, not packed keys: full locational-code depth even with many roots."""
    depth = 62
    domain, roots = Domain(np.zeros(2), np.ones(2)), Roots.build("grid", 2, 1024)
    # Root 1023 halves u0 repeatedly towards 1: locational codes 1, 3, 7, ... (always the right child).
    split_codes = [(1 << (k + 1)) - 1 for k in range(depth)]
    leaf_codes = [p << 1 for p in split_codes] + [(split_codes[-1] << 1) | 1]
    lo, hi = (host(b)[1023] for b in roots.bounds())
    z = [lo[0] + (hi[0] - lo[0]) * (1 - 0.5 ** (k + 1)) for k in range(depth)]
    others = [r for r in range(1024) if r != 1023]
    table = RoutingTable.build(
        domain, roots, leaf_root=others + [1023] * (depth + 1), leaf_locational_code=[1] * 1023 + leaf_codes,
        split_root=[1023] * depth, split_locational_code=split_codes, normal=np.tile([1.0, 0.0], (depth, 1)), offset=np.array(z),
    )  # fmt: skip
    q = xp.asarray([[float(hi[0]), float((lo[1] + hi[1]) / 2)]])
    leaf, outside = table.route(q)
    assert int(host(leaf)[0]) == table.n_leaves - 1 and not bool(host(outside)[0])
    again = RoutingTable.from_arrays(table.arrays())
    assert int(host(again.route(q)[0])[0]) == table.n_leaves - 1


@pytest.mark.parametrize("broken", ["nan_plane", "bad_shape", "unknown_root", "zero_width", "bad_bins"])
def test_loaded_routing_tables_are_validated(broken):
    domain, roots, tree = _tree()
    a = RoutingTable.build(domain, roots, **tree).arrays()
    if broken == "nan_plane":
        a["normal"] = a["normal"].copy()
        a["normal"][0, 0] = np.nan
    elif broken == "bad_shape":
        a["offset"] = a["offset"][:1]
    elif broken == "unknown_root":
        a["leaf_root"] = np.asarray(a["leaf_root"]).copy()
        a["leaf_root"][0] = 5
    elif broken == "zero_width":
        a["domain_upper"] = np.array([1.0, 0.0])
    else:
        a["root_bins"] = np.array([1, 0])
    with pytest.raises(ValueError):
        RoutingTable.from_arrays(a)


@pytest.mark.parametrize("query", [[[np.nan, 0.5]], [[0.5, np.inf]], [[0.5, 0.5, 0.5]]])
def test_routing_rejects_non_finite_or_misshaped_queries(query):
    domain, roots, tree = _tree()
    with pytest.raises(ValueError):
        RoutingTable.build(domain, roots, **tree).route(xp.asarray(query))


def test_cut_sums_match_direct_sums_on_both_sides_and_ignore_other_nodes():
    """Per-bin prefix/suffix sums equal each cut's directly formed Grams, node by node."""
    from src.art import SplitRows
    from src.numerics import sort_by_block_then_value

    rng = np.random.default_rng(5)
    counts = [12, 9, 12, 20]
    N = sum(counts)
    U = xp.asarray(rng.random((N, 3)))
    Y = xp.asarray(rng.standard_normal((N, 2)))
    Phi = xp.concatenate([U, xp.ones((N, 1))], axis=1)
    labels = xp.asarray(np.repeat(np.arange(4), counts))
    rows = SplitRows(U, Y, Phi, labels, xp.asarray(counts))
    s = U[:, 0] - 0.3 * U[:, 1]
    order = sort_by_block_then_value(s, labels)
    n = np.array(counts)
    pos = xp.asarray(np.clip(np.round(np.arange(1, 4)[None, :] * n[:, None] / 4), 2, (n - 2)[:, None]).astype(np.int64))
    GL, BL, CL, GR, BR, CR = (host(a) for a in rows.cut_sums(order, pos))
    P, Yh, o, starts = host(Phi), host(Y), host(order), np.r_[0, np.cumsum(counts)[:-1]]
    for k in range(4):
        srt = o[starts[k] : starts[k] + counts[k]]
        for i, cut in enumerate(host(pos)[k]):
            for side, (G, B, C) in ((srt[:cut], (GL, BL, CL)), (srt[cut:], (GR, BR, CR))):
                np.testing.assert_allclose(G[k, i], P[side].T @ P[side], rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(B[k, i], P[side].T @ Yh[side], rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(C[k, i], np.sum(Yh[side] ** 2), rtol=1e-12)


def _split_rows(rng, k=6, c=150, d=3, fd=2):
    import src.art.split_search as split_search

    counts = xp.full(k, c, dtype=xp.int64)
    counts[0] = c + 17
    N = int(counts.sum())
    U = xp.asarray(rng.uniform(0, 1, (N, d)))
    Phi = xp.concatenate([U, xp.ones((N, 1))], axis=1)
    Y = xp.asarray(rng.standard_normal((N, fd))) + xp.sin(5 * U[:, :1])
    rows = split_search.SplitRows(U, Y, Phi, xp.repeat(xp.arange(k), counts), counts)
    w = split_search.unit_rows(xp.asarray(rng.standard_normal((k, d))))
    z = xp.asarray(rng.uniform(0.3, 0.7, k)) * xp.sum(w, axis=1)
    return rows, w, z, xp.full(k, 0.05)


@pytest.mark.skipif(not __import__("src").IS_CUPY_BACKEND, reason="the fused soft-search kernels are the GPU path")
@pytest.mark.parametrize("plane_feature", [False, True])
def test_fused_soft_objective_and_step_match_the_generic_formulas(monkeypatch, plane_feature):
    import src.art.split_search as split_search

    def centred(rows):
        if plane_feature:
            rows.center = rows.reduce(rows.U) / rows.counts.astype(xp.float64)[:, None]
            rows.scale = xp.linspace(0.2, 0.7, int(rows.counts.shape[0]))  # the plane feature's length per node
        return rows

    rows, w, z, T = _split_rows(np.random.default_rng(3))
    rows = centred(rows)
    fused = split_search.soft_objective(rows, w, z, T, 1e-6)
    monkeypatch.setattr(split_search, "IS_CUPY_BACKEND", False)  # the generic xp formulas, on the same GPU arrays

    def xp_gates(rows, w, z, T, delta):  # the CPU branch is Numba (host arrays), so the formula itself
        s = (split_search.plane_scores(rows.U, w[rows.labels]) - z[rows.labels]) / T[rows.labels]
        sp, sm = split_search.sigmoid(s), split_search.sigmoid(-s)
        return delta + (1 - 2 * delta) * sm, delta + (1 - 2 * delta) * sp, sp * sm

    monkeypatch.setattr(split_search, "soft_gates", xp_gates)
    generic = split_search.soft_objective(centred(_split_rows(np.random.default_rng(3))[0]), w, z, T, 1e-6)
    for name, f, g in zip(("J", "g_w", "g_z", "rL", "rR", "pen"), fused[:6], generic[:6], strict=True):
        np.testing.assert_allclose(host(f), host(g), rtol=1e-11, atol=1e-14, err_msg=name)
    assert (fused.e is None) == (generic.e is None) == (not plane_feature)
    if plane_feature:
        for name in ("score", "scale", "e", "b"):
            f, g = host(getattr(fused, name)), host(getattr(generic, name))
            # e's rows are inner products that cancel to near zero, so their rounding follows the array's size
            np.testing.assert_allclose(f, g, rtol=1e-11, atol=1e-11 * np.abs(g).max(), err_msg=name)
    np.testing.assert_allclose(host(fused[7]), host(generic[7]), rtol=1e-12)
    # gap is the inner solves' rounding-level suboptimality: compare magnitudes only
    assert float(xp.max(xp.abs(fused[6]))) < 1e-20 and float(xp.max(xp.abs(generic[6]))) < 1e-20
    monkeypatch.setattr(split_search, "IS_CUPY_BACKEND", True)
    J, g_w, g_z, rL, rR, pen, gap, sp_sum, *_ = fused
    n = rows.counts.astype(xp.float64)
    w_f, z_f, active, stops = w.copy(), z.copy(), xp.ones(w.shape[0], dtype=bool), xp.zeros(4, dtype=xp.uint64)
    split_search.soft_step(rows, w_f, z_f, fused, T, n, 1e-6, active, stops, 12)
    # the sequential halving loop of the CPU path on the same inputs
    g = g_w - xp.sum(g_w * w, axis=1, keepdims=True) * w
    gn2 = xp.sum(g**2, axis=1) + g_z**2
    alpha = T / xp.sqrt(xp.maximum(gn2, 1e-300))
    margin = gap + 64 * np.finfo(float).eps * (xp.abs(J) + 1e-300)
    ws, zs, taken = w.copy(), z.copy(), xp.zeros(w.shape[0], dtype=bool)
    for _ in range(12):
        w_t, z_t = split_search.unit_rows(ws - alpha[:, None] * g), zs - alpha * g_z
        monkeypatch.setattr(split_search, "IS_CUPY_BACKEND", False)
        Ft = split_search.frozen_loss(rows, fused, w_t, z_t, T, 1e-6)
        monkeypatch.setattr(split_search, "IS_CUPY_BACKEND", True)
        acc = ~taken & (Ft <= J - 1e-4 * alpha * gn2) & (J - Ft > margin)
        ws, zs, taken, alpha = xp.where(acc[:, None], w_t, ws), xp.where(acc, z_t, zs), taken | acc, alpha * 0.5
    np.testing.assert_array_equal(host(active), host(taken))
    np.testing.assert_allclose(host(w_f), host(ws), atol=1e-14)
    np.testing.assert_allclose(host(z_f), host(zs), atol=1e-14)


@pytest.mark.skipif(not __import__("src").IS_CUPY_BACKEND, reason="the fused sampler and RNG kernels are the GPU path")
def test_fused_hit_and_run_and_uniform_pairs_match_the_generic_path(monkeypatch):
    import src.art.rng as art_rng
    import src.art.sampling as art_sampling

    keys = node_keys(3, xp.arange(5), xp.arange(5) + 7)
    fused = host(art_rng.counter_uniform_pairs(keys[:, None], 2, xp.arange(40)[None, :] * 3 + 11))
    rng = np.random.default_rng(0)
    w = rng.standard_normal(5)
    w /= np.linalg.norm(w)
    rows = np.stack([np.r_[w, 0.5 * w.sum() + 0.02], np.r_[-w, -(0.5 * w.sum() - 0.02)]])[None]
    geo = NodePolytopes(xp.asarray([0]), xp.asarray([2]), node_keys(0, xp.asarray([0]), xp.asarray([5])),
                        xp.asarray(rows), PURPOSE_TRAIN)  # fmt: skip
    sampler = HitAndRunSampler(Domain(np.zeros(5), np.ones(5)), Roots.build("box", 5, 1), walk_steps=20)

    def draw():
        return host(sampler.sample(ClusterPoints(xp.full((4, 5), 0.5), xp.asarray([4]), polytopes=geo), xp.asarray([2000])))

    X_fused = draw()
    monkeypatch.setattr(art_sampling, "IS_CUPY_BACKEND", False)
    monkeypatch.setattr(art_rng, "IS_CUPY_BACKEND", False)
    # the generic array-API walk (_steps); the CPU branch of _walk_fused is Numba on host arrays
    monkeypatch.setattr(art_sampling.HitAndRunSampler, "_walk_fused", lambda self, geo, o, dr, U, t0, t1, c: self._steps(geo, o, dr, U, t0, t1, c))
    np.testing.assert_array_equal(fused, host(art_rng.counter_uniform_pairs(keys[:, None], 2, xp.arange(40)[None, :] * 3 + 11)))
    np.testing.assert_allclose(X_fused, draw(), atol=1e-10)  # same moves; only fused-multiply-add rounding differs


def test_walks_above_256_dimensions_do_not_depend_on_the_chunk_size(monkeypatch):
    """Above the CUDA walk's 256-dimension limit CuPy walks chains in chunks; each chain keeps its own stream."""
    d = 300
    cut = np.r_[1.0, np.zeros(d - 1), 0.5]  # u0 <= 0.5
    seeds = np.random.default_rng(2).random((4, d)) * np.r_[0.5, np.ones(d - 1)]

    def draw():
        geo = NodePolytopes(xp.asarray([0]), xp.asarray([2]), node_keys(1, xp.asarray([0]), xp.asarray([2])),
                            xp.asarray(cut[None, None, :]), PURPOSE_TRAIN)  # fmt: skip
        sampler = HitAndRunSampler(Domain(np.zeros(d), np.ones(d)), Roots.build("box", d, 1), walk_steps=8)
        return host(sampler.sample(ClusterPoints(xp.asarray(seeds), xp.asarray([4]), polytopes=geo), xp.asarray([300])))

    whole = draw()
    monkeypatch.setattr(HitAndRunSampler, "CHUNK_ELEMENTS", 20_000)  # about 13 chains per chunk at d = 300
    np.testing.assert_array_equal(draw(), whole)
    assert np.all((whole >= 0) & (whole <= 1)) and np.all(whole[:, 0] <= 0.5)
    assert not np.any((whole[:, None, :] == seeds[None]).all(axis=2))  # every point left its start


def test_soft_gates_match_the_logistic_formula():
    """The fused gates (CUDA on the GPU, Numba on the CPU) against the plain formula, including s = 0 and large |s|."""
    import src.art.split_search as split_search

    rows, w, z, _ = _split_rows(np.random.default_rng(5))
    T = xp.asarray(np.r_[1e-3, np.full(int(w.shape[0]) - 1, 0.05)])
    WL, WR, sp_sm = split_search.soft_gates(rows, w, z, T, 1e-6)
    s = host((xp.sum(rows.U * w[rows.labels], axis=1) - z[rows.labels]) / T[rows.labels])
    sp = np.where(s >= 0, 1 / (1 + np.exp(-np.abs(s))), np.exp(-np.abs(s)) / (1 + np.exp(-np.abs(s))))
    sm = np.where(-s >= 0, 1 / (1 + np.exp(-np.abs(s))), np.exp(-np.abs(s)) / (1 + np.exp(-np.abs(s))))
    np.testing.assert_allclose(host(WL), 1e-6 + (1 - 2e-6) * sm, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(host(WR), 1e-6 + (1 - 2e-6) * sp, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(host(sp_sm), sp * sm, rtol=1e-12, atol=1e-300)


def test_median_neighbour_distance_is_the_median_of_each_nodes_nearest_neighbour_distances():
    """Per node, over its first SOFT_NN_POINTS rows only, from coordinate differences."""
    from src.art.split_search import SOFT_NN_POINTS, SplitRows, median_neighbour_distance

    if __import__("src").IS_CUPY_BACKEND:
        pytest.skip("median_nn runs on the CPU only")
    rng = np.random.default_rng(5)
    counts = [3, 40, SOFT_NN_POINTS + 30]
    U = rng.random((sum(counts), 4))
    labels = np.repeat(np.arange(3), counts)
    rows = SplitRows(U, U[:, :1], np.c_[U, np.ones(len(U))], labels, np.asarray(counts))
    expected = []
    for start, count in zip(np.r_[0, np.cumsum(counts)[:-1]], counts):
        P = U[start:start + min(count, SOFT_NN_POINTS)]
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        np.fill_diagonal(D, np.inf)
        expected.append(np.median(D.min(axis=1)))
    np.testing.assert_array_equal(median_neighbour_distance(rows), expected)


def _anisotropic_rows(rng, U=None, k=4, c=400, d=3):
    """Stretched nodes with a linear output and a crease ``|a^T u - 0.3|`` along the unit normal ``a``."""
    from src.art import SplitRows

    a = np.array([0.6, -0.48, 0.64])
    a /= np.linalg.norm(a)
    U = rng.random((k * c, d)) * np.array([1.0, 0.3, 0.6]) if U is None else U
    Y = np.stack([U @ np.array([1.0, 2.0, 3.0]), np.abs(U @ a - 0.3)], axis=1)
    Phi = np.concatenate([U, np.ones((k * c, 1))], axis=1)
    rows = SplitRows(xp.asarray(U), xp.asarray(Y), xp.asarray(Phi), xp.asarray(np.repeat(np.arange(k), c)),
                     xp.asarray(np.full(k, c)))  # fmt: skip
    return rows, a


def _whitened_plan(d=3, **art):
    from src.art import ARTPlan
    from src.config import TrainingConfig

    cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0] * d, [1] * d),
                         art={"sample_multiplier": 10, "soft_coordinates": "whitened", "moment_directions": True,
                              "soft_iters": 40, **art})  # fmt: skip
    return ARTPlan(cfg, d, 2, Domain(np.zeros(d), np.ones(d)), Roots.build("box", d, 1))


def test_whitened_soft_search_is_affine_invariant_and_its_cut_reproduces_the_whitened_partition():
    """An affine map of the nodes rotates their whitened points, which the soft search does not see."""
    rows, _ = _anisotropic_rows(np.random.default_rng(0))
    plan = _whitened_plan()
    frame = plan._node_frame(rows)
    lab, U = host(rows.labels), host(rows.U)
    for k in range(4):
        v = host(frame.V)[lab == k]
        np.testing.assert_allclose(v.mean(axis=0), 0, atol=1e-13)
        np.testing.assert_allclose(np.cov(v.T, bias=True), np.eye(3), atol=1e-12)
    w0, z0 = np.tile([[1.0, 0.0, 0.0]], (4, 1)), np.full(4, 0.2)
    seen = {}
    soft = plan._soft_refine

    def recorded(r, w, z, progress, minimum):
        seen["v"] = soft(r, w, z, progress, minimum)
        return seen["v"]

    plan._soft_refine = recorded
    w, z = map(host, plan._whitened_soft_refine(rows, xp.asarray(w0), xp.asarray(z0), frame, None))
    wv, zv = map(host, seen["v"][:2])
    right = np.sum(U * w[lab], axis=1) >= z[lab]
    np.testing.assert_array_equal(right, np.sum(host(frame.V) * wv[lab], axis=1) >= zv[lab])
    assert not np.allclose(w, w0)  # every node moved, so the cut is the mapped plane's

    A, c = np.array([[2.0, 0.5, 0.0], [0.1, 1.0, 0.3], [0.0, -0.2, 0.7]]), np.array([0.3, -1.0, 2.0])
    mapped, _ = _anisotropic_rows(None, U @ A.T + c)
    mapped.Y = rows.Y  # the same outputs at the mapped points
    w0m = np.linalg.solve(A.T, w0.T).T
    norm = np.linalg.norm(w0m, axis=1)
    z0m, w0m = (z0 + w0m @ c) / norm, w0m / norm[:, None]
    other = _whitened_plan()
    wm, zm = map(host, other._whitened_soft_refine(mapped, xp.asarray(w0m), xp.asarray(z0m),
                                                   other._node_frame(mapped), None))  # fmt: skip
    np.testing.assert_array_equal(np.sum(host(mapped.U) * wm[lab], axis=1) >= zm[lab], right)


@pytest.mark.parametrize("plane_feature", [False, True])
def test_soft_search_drops_stopped_nodes_without_changing_any_result(plane_feature, monkeypatch):
    """A batch whose nodes stop after different numbers of steps gives each node the bits of searching it alone."""
    from src.art import SplitRows

    rng = np.random.default_rng(3)
    k, d, counts = 12, 3, np.array([60, 75, 90] * 4)
    lab = np.repeat(np.arange(k), counts)
    U = rng.random((len(lab), d))
    a = rng.normal(size=(k, d))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    t = np.sum((U - 0.5) * a[lab], axis=1)
    # Half of the nodes are zero, so they stop at once; the others search on, and stop at different steps.
    Y = np.where(lab % 4 == 0, np.abs(t), np.where(lab % 4 == 1, np.tanh(9 * t), 0.0))[:, None] * 50
    Phi = np.c_[U, np.ones(len(U))]
    w0, z0 = np.tile(np.eye(d)[0], (k, 1)), np.full(k, 0.45)
    z0[5] = np.nan  # a node without a start plane is never active

    def search(nodes):
        m = np.isin(lab, nodes)
        center = np.stack([U[lab == i].mean(axis=0) for i in nodes]) if plane_feature else None
        rows = SplitRows(xp.asarray(U[m]), xp.asarray(Y[m]), xp.asarray(Phi[m]), xp.asarray(np.searchsorted(nodes, lab[m])),
                         xp.asarray(counts[nodes]), center=None if center is None else xp.asarray(center))  # fmt: skip
        if plane_feature:
            rows.spread = xp.asarray(np.stack([np.linalg.cholesky(np.cov(U[lab == i].T)).T for i in nodes]))
        plan = _whitened_plan(soft_iters=400)
        return [host(x) for x in plan._soft_refine(rows, xp.asarray(w0[nodes]), xp.asarray(z0[nodes]), None)], plan.counters

    sizes, subset = [], SplitRows.subset

    def recorded(self, nodes, *, fits=True):
        sizes.append((int(self.counts.shape[0]), int(nodes.shape[0]), fits))
        return subset(self, nodes, fits=fits)

    monkeypatch.setattr(SplitRows, "subset", recorded)
    batch, counters = search(np.arange(k))
    assert any(fits for _, _, fits in sizes), "no node was dropped: the test covers nothing"
    assert all(2 * kept < held for held, kept, _ in sizes)
    alone = [search(np.array([i])) for i in range(k)]
    for j, name in enumerate(("w", "z", "moved")):
        np.testing.assert_array_equal(batch[j], np.concatenate([r[0][j] for r in alone]), err_msg=name)
    assert counters == {key: sum(r[1][key] for r in alone) for key in counters}
    assert batch[2].any() and not batch[2][5]


def test_the_cpu_walk_is_cached_on_disk_and_takes_the_stream_constants_as_arguments(tmp_path):
    """A second process loads the compiled walk instead of compiling it, and other multipliers reach the loaded code."""
    code = (
        "import json, numpy as np\n"
        "from src.art import rng\n"
        "from src.art.walk_cpu import hr_walk_cpu, mix\n"
        "u = np.uint64\n"
        "out = [int(mix(u(12345), u(rng.MIX1), u(m))) for m in (rng.MIX2, 7)]\n"
        "same = int(rng._mix64(np.array([12345], dtype=np.uint64))[0])\n"
        "def walk(m2):\n"
        "    U, one = np.full((1, 2), 0.5), np.zeros(1, np.int64)\n"
        "    hr_walk_cpu(U, np.zeros(1, bool), one, one, np.ones(1, u), np.zeros((1, 0, 3)), one, np.zeros((1, 2)), np.ones((1, 2)),\n"
        "                np.zeros((1, 2)), 2, 0, 0, 1, 0, 0, 3, 100, 1, u(5), u(rng.MIX1), u(m2), 1e-12)\n"
        "    return U[0].tolist()\n"
        "hits = lambda f: sum(f.stats.cache_hits.values())\n"
        "walks = [walk(rng.MIX2), walk(7)]\n"
        "print(json.dumps([out, same, walks, [hits(mix), hits(hr_walk_cpu)]]))\n"
    )
    env = os.environ | {"NUMBA_CACHE_DIR": str(tmp_path), "SURROGATE_DEVICE": "cpu", "SURROGATE_MPI": "off"}
    root = Path(__file__).resolve().parents[2]
    runs = [json.loads(subprocess.run([sys.executable, "-c", code], cwd=root, env=env, check=True, capture_output=True, text=True)
                       .stdout.splitlines()[-1]) for _ in range(2)]  # fmt: skip
    for (value, other), same, (point, moved), _ in runs:
        assert value == same != other
        assert point != moved and all(0 < x < 1 for x in point + moved)
    assert runs[0][2] == runs[1][2]
    assert [hits for *_, hits in runs] == [[0, 0], [1, 1]]


def test_whitened_soft_search_without_steps_keeps_the_bins_plane_exactly():
    rows, _ = _anisotropic_rows(np.random.default_rng(1))
    plan = _whitened_plan(soft_iters=0)
    w0, z0 = xp.asarray(np.tile([[0.0, 1.0, 0.0]], (4, 1))), xp.asarray([0.1, 0.12, np.nan, 0.15])
    w, z = plan._whitened_soft_refine(rows, w0, z0, plan._node_frame(rows), None)
    np.testing.assert_array_equal(host(w), host(w0))
    np.testing.assert_array_equal(host(z), host(z0))


def test_phd_moment_direction_is_the_crease_normal_of_the_curved_output():
    """The linear output has no residual curvature, so the crease output's largest eigenvalue picks the direction."""
    rows, a = _anisotropic_rows(np.random.default_rng(2))
    plan = _whitened_plan()
    frame = plan._node_frame(rows)
    w = host(plan._moment_directions(rows, frame)[0])
    assert np.all(np.abs(w @ a) > 0.95)
    # The same direction from a Cholesky whitening on the host: whitenings differ by a rotation.
    U, Y, lab = host(rows.U), host(rows.Y)[:, 1], host(rows.labels)
    for k in range(4):
        u, y = U[lab == k], Y[lab == k]
        du = u - u.mean(axis=0)
        C = du.T @ du / len(u)
        L = np.linalg.cholesky(C + 1e-14 * np.trace(C) * np.eye(3))
        v = np.linalg.solve(L, du.T).T
        yc = y - y.mean()
        r = yc - v @ (v.T @ yc / len(u))
        ev, E = np.linalg.eigh((v * r[:, None]).T @ v / len(u))
        ref = np.linalg.solve(L.T, E[:, np.argmax(np.abs(ev))])
        ref /= np.linalg.norm(ref)
        np.testing.assert_allclose(w[k] * np.sign(w[k] @ ref), ref, rtol=1e-9, atol=1e-9)


def test_slope_moment_direction_is_the_affine_fit_gradient_of_the_steepest_output_and_both_join_the_bank():
    """
    The slope is the least-squares gradient in u of the output whose fit explains the most variance,
    here a steep linear output beside a gentle slope under a bowl, on anisotropic points.
    """
    rng = np.random.default_rng(3)
    k, c, g = 4, 400, np.array([0.3, -1.0, 0.5])
    U = rng.random((k * c, 3)) * np.array([1.0, 0.3, 0.6])
    Y = np.stack([0.05 * (U @ g) + np.sum((U - 0.4) ** 2, axis=1), 3.0 * (U @ np.array([1.0, 2.0, -1.0]))], axis=1)
    Phi = np.concatenate([U, np.ones((k * c, 1))], axis=1)
    rows = _rows_with_outputs(_anisotropic_rows(None, U)[0], Y)
    plan = _whitened_plan()
    frame = plan._node_frame(rows)
    phd, slope = map(host, plan._moment_directions(rows, frame))
    for j in range(k):
        sl = slice(j * c, (j + 1) * c)
        ref = np.linalg.lstsq(Phi[sl], Y[sl, 1], rcond=None)[0][:3]
        np.testing.assert_allclose(slope[j], ref / np.linalg.norm(ref), rtol=1e-9, atol=1e-9)
        # Alone, the bowl's output picks its own affine gradient.
        own = host(plan._moment_directions(_rows_with_outputs(rows, Y[:, :1]), frame)[1])[j]
        ref0 = np.linalg.lstsq(Phi[sl], Y[sl, 0], rcond=None)[0][:3]
        np.testing.assert_allclose(own, ref0 / np.linalg.norm(ref0), rtol=1e-9, atol=1e-9)
    keys = xp.arange(k, dtype=xp.uint64)
    lead = xp.asarray(np.tile([[1.0, 0.0, 0.0]], (k, 1)))
    eye = xp.asarray(np.tile(np.eye(3), (k, 1, 1)))
    bank = plan._direction_bank(rows, lead, eye, eye, xp.ones(3), keys, frame, rows)
    assert bank.shape == (k, plan.settings.n_directions + 2, 3)
    np.testing.assert_array_equal(host(bank[:, -2]), phd)
    np.testing.assert_array_equal(host(bank[:, -1]), slope)


def test_slope_moment_direction_of_a_constant_node_is_invalid():
    rows, _ = _anisotropic_rows(np.random.default_rng(4))
    flat = _rows_with_outputs(rows, np.full((int(rows.U.shape[0]), 1), 2.0))
    plan = _whitened_plan()
    assert np.all(np.isnan(host(plan._moment_directions(flat, plan._node_frame(flat))[1])))


def _rows_with_outputs(rows, Y):
    from src.art import SplitRows

    return SplitRows(rows.U, xp.asarray(Y), rows.Phi, rows.labels, rows.counts)


@pytest.mark.parametrize("options,message", [
    ({"soft_coordinates": "rotated"}, "soft_coordinates"),
    ({"soft_coordinates": "whitened", "split_search": "bins"}, "soft_coordinates"),
    ({"moment_directions": "yes"}, "moment_directions"),
    ({"moment_directions": True, "split_search": "gap"}, "moment_directions"),
])
def test_invalid_whitening_and_moment_settings(options, message):
    from src.config import ARTSettings

    with pytest.raises(ValueError, match=message):
        ARTSettings(**options)


def test_hard_sse_is_infinite_where_a_childs_fit_is_not_finite():
    """A one-row child without a ridge has NaN coefficients; its infinite SSE loses to any finite one, in either order."""
    from src.art import SplitRows, hard_sse

    u = np.linspace(0.0, 1.0, 11)[:, None]
    rows = SplitRows(xp.asarray(u), xp.asarray(np.abs(u - 0.5)), xp.asarray(np.hstack([u, np.ones_like(u)])),
                     xp.zeros(11, dtype=xp.int64), xp.asarray([11]), ridge=0.0)  # fmt: skip
    w = xp.asarray([[1.0]])
    thin, ok = hard_sse(rows, w, xp.asarray([0.05]), 1)  # one row on the left
    assert bool(ok[0]) and float(thin[0]) == np.inf
    even, _ = hard_sse(rows, w, xp.asarray([0.45]), 1)
    assert np.isfinite(float(even[0]))
    for first, second in ((thin, even), (even, thin)):
        assert float(xp.minimum(first, second)[0]) == float(even[0])


def test_whitened_soft_search_keeps_a_move_of_the_offset_alone():
    """A 1-D node's search can only move its cut; the moved cut is kept, closer to the kink of max(u - 0.7, 0)."""
    from src.art import SplitRows

    u = np.linspace(0.0, 1.0, 101)[:, None]
    y = np.maximum(u - 0.7, 0.0)
    rows = SplitRows(xp.asarray(u), xp.asarray(np.hstack([y, y])), xp.asarray(np.hstack([u, np.ones_like(u)])),
                     xp.zeros(101, dtype=xp.int64), xp.asarray([101]))  # fmt: skip
    plan = _whitened_plan(d=1, moment_directions=False)
    w, z = map(host, plan._whitened_soft_refine(rows, xp.asarray([[1.0]]), xp.asarray([0.5]), plan._node_frame(rows), None))
    assert w[0, 0] == 1.0 and 0.55 < z[0] < 0.8


def test_affine_proxy_screen_does_not_depend_on_the_nodes_scale():
    """A node shrunk by 1e-3 has the same whitened points and plane feature, so the proxy ranks its cuts the same."""
    from src.art import ARTPlan, SplitRows, hard_sse
    from src.config import TrainingConfig

    rng = np.random.default_rng(5)
    a = np.array([0.6, -0.48, 0.64])
    U = rng.uniform(0, 1, (600, 3))
    Y = np.stack([np.abs(U @ a - 0.4), (U @ a - 0.4) ** 4], axis=1)
    cfg = TrainingConfig(atol=1e-3, algorithm="art", domain=([0] * 3, [1] * 3), local_model="quadratic_lsq",
                         art={"sample_multiplier": 10, "affine_search_from": 10})  # fmt: skip
    plan = ARTPlan(cfg, 3, 2, Domain(np.zeros(3), np.ones(3)), Roots.build("box", 3, 1))
    Phi = plan.model.features(xp.asarray(U - U.mean(axis=0)))  # the leaf features of both nodes, so both residuals agree
    w = xp.asarray(a[None, :] / np.linalg.norm(a))
    sse = []
    for points in (U, 0.5 + 1e-3 * (U - 0.5)):
        quad = SplitRows(xp.asarray(points), xp.asarray(Y), Phi, xp.zeros(600, dtype=xp.int64), xp.asarray([600]))
        search = plan._search_rows(quad, plan._node_frame(quad))
        fits, _, _ = search.at_plane(w)
        mid = float(xp.median(plane_scores(quad.U, w[quad.labels])))
        sse.append(float(hard_sse(fits, w, xp.asarray([mid]), 10)[0][0]))
    np.testing.assert_allclose(sse[1], sse[0], rtol=1e-6)
