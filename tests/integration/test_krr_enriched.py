"""KRR-enriched leaves (``KRREnrichedModel``): the base model's tree, with a kernel ridge correction per leaf."""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from src import xp
from src.components.local_models import (
    KRR_KERNELS,
    AffineLSQModel,
    KRREnrichedModel,
    _pivoted_cholesky,
)
from src.components.modes import SurrogateMode
from src.config import TrainingConfig
from src.surrogate import AdaptiveSurrogate
from tests._helpers import host, train_surrogate

rng = np.random.default_rng(5)
X_TRAIN = rng.uniform(-1, 1, (3_000, 2))
X_QUERY = rng.uniform(-1, 1, (2_000, 2))


def smooth_f(x):
    return (xp.sin(2.0 * x[:, 0]) * xp.cos(1.5 * x[:, 1]) + x[:, 0] ** 2)[:, None]


def train(local_model=None, **kw):
    opts = {"atol": 0.01, "rtol": 0.01, "num_initial_clusters": 4, "min_pts_per_cluster": 60, "max_levels": 4,
            "fallback_leaves": True, "use_work_stealing": False, **kw}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the max_levels warning
        return train_surrogate(X_TRAIN, AdaptiveSurrogate(), f_fn=smooth_f, local_model=local_model, **opts)


def held_out_error(s) -> float:
    pred, _ = s.predict(xp.asarray(X_QUERY))
    truth = host(smooth_f(xp.asarray(X_QUERY)))
    return float(np.linalg.norm(host(pred) - truth) / np.linalg.norm(truth))


def test_the_enrichment_keeps_the_base_models_tree_and_lowers_the_held_out_error():
    base, krr = train(), train(("krr_enriched", {"krr_enriching": "sequential"}))
    assert krr.N_src == base.N_src
    for name in ("X_src", "trust_matrices_src", "E_cluster_abs_src", "counts_src", "fallback_src"):
        np.testing.assert_array_equal(host(getattr(krr, name)), host(getattr(base, name)))
    for name in ("A_fit", "b_fit"):  # the base model's own parameters are untouched
        np.testing.assert_array_equal(host(krr.leaf_params[name]), host(base.leaf_params[name]))
    assert held_out_error(krr) < held_out_error(base)
    before, after = host(krr.leaf_params["krr_max_abs_before"]), host(krr.leaf_params["krr_max_abs_after"])
    assert np.median(after / before) < 1  # most leaves improve at their own points


def test_the_configuration_resolves_the_base_model_and_the_centre_cap():
    model = TrainingConfig(atol=0.1, min_pts_per_cluster=73, local_model="krr_enriched").components().local_model
    assert isinstance(model, KRREnrichedModel) and isinstance(model.base, AffineLSQModel)
    assert model.krr_enriching == "sequential" and model.points_per_leaf == 73 and model.max_centers(3) == 14  # floor(0.2 * 73)
    model = TrainingConfig(atol=0.1, local_model=("krr_enriched", {"points_per_leaf": 40, "max_center_fraction": 0.2})).components().local_model
    assert model.max_centers(3) == 8
    art = TrainingConfig(atol=0.1, algorithm="art", domain=([0, 0], [1, 1]), local_model="krr_enriched").components().local_model
    assert art.points_per_feature == 50.0 and art.max_centers(2) == 30  # floor(0.2 * ceil(50 * 3))
    assert art.krr_enriching == "krr-poly"  # each plan's default
    explicit = TrainingConfig(atol=0.1, local_model=("krr_enriched", {"krr_enriching": "krr-poly"})).components().local_model
    assert explicit.krr_enriching == "krr-poly"
    with pytest.raises(ValueError, match="kernel"):
        KRREnrichedModel(kernel="no_such_kernel")
    with pytest.raises(ValueError, match="krr_enriching"):
        KRREnrichedModel(krr_enriching="joint")
    with pytest.raises(ValueError, match="max_center_fraction"):
        KRREnrichedModel(max_center_fraction=0.0)


def test_saved_models_predict_the_same_after_loading(tmp_path):
    s = train("krr_enriched")
    loaded = AdaptiveSurrogate.load_model(s.save_model(tmp_path / "krr"))
    assert isinstance(loaded.local_model, KRREnrichedModel) and loaded.local_model.settings() == s.local_model.settings()
    np.testing.assert_array_equal(host(loaded.predict(xp.asarray(X_QUERY))[0]), host(s.predict(xp.asarray(X_QUERY))[0]))


def test_training_is_deterministic():
    a, b = train("krr_enriched"), train("krr_enriched")
    for name in ("krr_alpha", "krr_centers", "krr_whiten", "krr_rank"):
        np.testing.assert_array_equal(host(a.leaf_params[name]), host(b.leaf_params[name]))


def test_blended_neighbours_evaluate_each_candidate_as_a_single_leaf_would():
    s = train("krr_enriched")
    params = s.model_params()
    X = xp.asarray(X_QUERY[:300])
    ids = xp.asarray(np.random.default_rng(1).integers(0, s.N_src, (300, 3)))
    both = s.local_model.evaluate(params, X, ids)
    for j in range(3):
        np.testing.assert_allclose(host(both[:, j]), host(s.local_model.evaluate(params, X, ids[:, j])), rtol=1e-12, atol=1e-14)


def test_a_leaf_adds_centres_until_the_nystrom_traces_error_is_within_ten_lambdas():
    """Without the cap, the fewest centres with trace(K - K_hat) <= _KRR_TRACE_FACTOR lambda (K_hat from the centres)."""
    from src.components.local_models import _KRR_TRACE_FACTOR

    data, params = jump_leaves(K=3)
    final = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, max_center_fraction=1.0,
                             krr_enriching="krr-poly").finalize(data, params)  # fmt: skip
    kern, labels, X = KRR_KERNELS["gaussian"], host(data.labels), host(data.X)

    def nystrom_trace(Z, C):
        Phi = host(kern(xp.asarray(np.sum((Z[:, None] - C) ** 2, axis=2))))
        L = np.linalg.cholesky(host(kern(xp.asarray(np.sum((C[:, None] - C) ** 2, axis=2)))))
        return len(Z) - np.sum(np.linalg.solve(L, Phi.T) ** 2)  # trace(K - Phi K_zz^-1 Phi^T), with k(0) = 1

    for k in range(3):
        r, bound = int(host(final["krr_rank"])[k]), _KRR_TRACE_FACTOR * host(final["krr_lambda"])[k]
        Z, C = X[labels == k] @ host(final["krr_whiten"])[k].T, host(final["krr_centers"])[k]
        assert r < 200 and nystrom_trace(Z, C[:r]) <= 2 * bound and nystrom_trace(Z, C[:r - 1]) > bound


def test_the_cap_bounds_the_rank_and_the_padded_slots_carry_nothing():
    capped = train(("krr_enriched", {"max_center_fraction": 0.05}))
    r = host(capped.leaf_params["krr_rank"])
    assert capped.leaf_params["krr_alpha"].shape[1] == 3 and np.all(r == 3)  # floor(0.05 * 60)
    alpha, centres = host(capped.leaf_params["krr_alpha"]), host(capped.leaf_params["krr_centers"])
    assert all(not np.any(alpha[k, r[k]:]) and not np.any(centres[k, r[k]:]) for k in range(capped.N_src))
    assert np.isfinite(host(capped.predict(xp.asarray(X_QUERY))[0])).all()


@pytest.mark.parametrize("kernel", sorted(KRR_KERNELS))
def test_every_kernel_lowers_the_residuals_on_the_leaves(kernel):
    s = train(("krr_enriched", {"kernel": kernel}))
    before, after = host(s.leaf_params["krr_max_abs_before"]), host(s.leaf_params["krr_max_abs_after"])
    assert np.median(after / before) < 1.0


def train_art(local_model=None, **art):
    from src.config import ARTSettings

    opts = {"atol": 1e-3, "rtol": 1e-3, "algorithm": "art", "domain": ([-1.0, -1.0], [1.0, 1.0]), "max_levels": 5,
            "use_work_stealing": False, "art": ARTSettings(sample_multiplier=20, **art)}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return train_surrogate(X_TRAIN[:60], AdaptiveSurrogate(), f_fn=smooth_f, local_model=local_model, **opts)


@pytest.mark.parametrize("store_trust_matrix", [True, False])
def test_art_leaves_keep_their_tree_and_route_to_the_enriched_model(store_trust_matrix):
    base = train_art(store_trust_matrix=store_trust_matrix)
    krr = train_art("krr_enriched", store_trust_matrix=store_trust_matrix)
    a, b = base.routing.arrays(), krr.routing.arrays()
    for name in ("normal", "offset", "leaf_locational_code"):
        np.testing.assert_array_equal(host(a[name]), host(b[name]))
    assert krr.local_model.max_centers(2) == 12  # floor(0.2 * ceil(20 * 3))
    assert (krr.trust_matrices_src is not None) == store_trust_matrix  # computed for the fit, stored only if asked
    assert held_out_error(krr) < held_out_error(base)


def jump_f(x):
    """Affine on each side of a circle, with a jump across it: a smooth kernel rings at the jump."""
    inside = (x[:, 0] ** 2 + x[:, 1] ** 2) < 0.4
    return (xp.where(inside, 1.0 + 0.3 * x[:, 0], 0.2 * x[:, 1]))[:, None]


def train_jump(**krr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return train_surrogate(X_TRAIN, AdaptiveSurrogate(), f_fn=jump_f, local_model=("krr_enriched", krr), atol=1e-3,
                               rtol=1e-3, num_initial_clusters=4, min_pts_per_cluster=60, max_levels=4,
                               fallback_leaves=True, use_work_stealing=False)  # fmt: skip


def test_the_fallback_keeps_every_leaf_at_least_as_good_as_its_base_model():
    # krr-poly, whose joint polynomial rings across the jump; the sequential fit of this case does not.
    kept, raw = train_jump(krr_enriching="krr-poly"), train_jump(krr_enriching="krr-poly", fallback=False)
    b, a = host(raw.leaf_params["krr_max_abs_before"]), host(raw.leaf_params["krr_max_abs_after"])
    assert np.any(a > b)  # without it, leaves across the jump get worse at their own points
    b, a, active = (host(kept.leaf_params[k]) for k in ("krr_max_abs_before", "krr_max_abs_after", "krr_active"))
    assert np.all(a <= b) and not active.all() and active.any()
    np.testing.assert_array_equal(host(kept.leaf_params["krr_alpha"])[~active[:, 0], :, 0], 0.0)


def test_kernel_only_replaces_the_base_model_on_its_active_outputs():
    base, krr = train(), train(("krr_enriched", {"krr_enriching": "kernel_only"}))
    np.testing.assert_array_equal(host(krr.X_src), host(base.X_src))  # the same tree
    params, X = krr.model_params(), xp.asarray(X_QUERY)
    leaf = xp.asarray(np.random.default_rng(2).integers(0, krr.N_src, len(X_QUERY)))
    alone = host(krr.local_model.correction(params, X, leaf))
    active = host(krr.leaf_params["krr_active"])[host(leaf)]
    pred = host(krr.local_model.evaluate(params, X, leaf))
    assert active.any()
    np.testing.assert_array_equal(pred[active], alone[active])  # the KRR model alone, no base term
    np.testing.assert_array_equal(pred[~active], host(base.local_model.evaluate(base.model_params(), X, leaf))[~active])
    b, a = host(krr.leaf_params["krr_max_abs_before"]), host(krr.leaf_params["krr_max_abs_after"])
    assert np.all(a <= b) and held_out_error(krr) < held_out_error(base)


@pytest.mark.parametrize("kernel", sorted(KRR_KERNELS))
def test_the_compiled_correction_evaluates_the_kernel_formulas(kernel):
    """Prediction's compiled loop (Numba on the CPU, kernels/krr.cu on the GPU) against KRR_KERNELS on whole arrays."""
    s = train(("krr_enriched", {"kernel": kernel}))
    params, X = s.model_params(), xp.asarray(X_QUERY)
    leaf = xp.asarray(np.random.default_rng(3).integers(0, s.N_src, len(X_QUERY)))
    W, C, alpha, rank = (host(params[k])[host(leaf)] for k in ("krr_whiten", "krr_centers", "krr_alpha", "krr_rank"))
    Z = np.einsum("nab,nb->na", W, X_QUERY)
    q = np.sum((Z[:, None, :] - C) ** 2, axis=2)
    phi = host(KRR_KERNELS[kernel](xp.asarray(q))) * (np.arange(C.shape[1]) < rank[:, None])
    np.testing.assert_allclose(host(s.local_model.correction(params, X, leaf)), np.einsum("np,npf->nf", phi, alpha),
                               rtol=1e-12, atol=1e-14 * np.abs(alpha).max())  # fmt: skip


def jump_leaves(K=3, n=200, d=2):
    """``K`` leaves of ``n`` points each across ``jump_f``'s circle, fitted by the quadratic base model, ready for finalize."""
    from src.components.local_models import ClusterFitData, QuadraticLSQModel
    from src.components.trust_regions import trust_region_shapes

    g = np.random.default_rng(7)
    X = np.concatenate([g.uniform(-1, 1, (n, d)) * 0.4 + g.uniform(-0.5, 0.5, d) for _ in range(K)])
    labels = np.repeat(np.arange(K), n)
    Xd = xp.asarray(X)
    F = jump_f(Xd)
    counts, starts = xp.full(K, n), xp.arange(K) * n
    centroids = xp.asarray(np.stack([X[labels == k].mean(0) for k in range(K)]))
    data = ClusterFitData(X=Xd, F=F, G=None, labels=xp.asarray(labels), starts=starts, counts=counts, centroids=centroids,
                          f_c=xp.zeros((K, 1)), g_c=None,
                          trust_matrix=trust_region_shapes(Xd, centroids, xp.asarray(labels), counts, 1e-6))  # fmt: skip
    return data, QuadraticLSQModel(fit="lstsq").fit(data)


def test_krr_poly_solves_the_penalized_least_squares_of_polynomial_and_kernel_together():
    """
    Per leaf, against a dense solve of min |Phi alpha + P mu - y|^2 + lambda alpha^T K_zz alpha with the
    leaf's own lambda (``krr_lambda``).
    """
    data, params = jump_leaves()
    model = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, fallback=False,
                             krr_enriching="krr-poly")  # fmt: skip
    final = model.finalize(data, params)
    full = {**params, **final, "centroids": data.centroids}
    pred = host(model.evaluate(full, data.X, data.labels))
    X, y, labels = host(data.X), host(data.F)[:, 0], host(data.labels)
    kern = KRR_KERNELS[model.kernel]
    for k in range(len(host(data.counts))):
        rows = labels == k
        r = int(host(final["krr_rank"])[k])
        W, C = host(final["krr_whiten"])[k], host(final["krr_centers"])[k, :r]
        Phi = host(kern(xp.asarray(np.sum(((X[rows] @ W.T)[:, None] - C) ** 2, axis=2))))
        Kzz = host(kern(xp.asarray(np.sum((C[:, None] - C) ** 2, axis=2))))
        P = host(model.base.features(xp.asarray((X[rows] - host(data.centroids)[k]) / host(params["radius"])[k])))
        n, p = Phi.shape
        L = np.linalg.cholesky(host(final["krr_lambda"])[k] * Kzz)
        A = np.block([[Phi, P], [L.T, np.zeros((p, P.shape[1]))]])
        ref = np.linalg.lstsq(A, np.r_[y[rows], np.zeros(p)], rcond=None)[0]
        alpha = host(final["krr_alpha"])[k, :r, 0]

        def objective(fit, a, y=y[rows], L=L):
            return np.sum((fit - y) ** 2) + np.sum((L.T @ a) ** 2)

        ref_obj = objective(A[:n] @ ref, ref[:p])
        assert objective(pred[rows, 0], alpha) == pytest.approx(ref_obj, rel=1e-7)
        np.testing.assert_allclose(pred[rows, 0], A[:n] @ ref, atol=1e-6 * np.abs(y).max())
        # The sequential fit only alternates once between the two: a higher objective.
        res = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, fallback=False,
                               krr_enriching="sequential")  # fmt: skip
        rf = res.finalize(data, params)
        np.testing.assert_array_equal(host(rf["krr_centers"]), host(final["krr_centers"]))  # centres depend on the points only
        rp = host(res.evaluate({**params, **rf, "centroids": data.centroids}, data.X, data.labels))[rows, 0]
        assert objective(rp, host(rf["krr_alpha"])[k, :r, 0]) > ref_obj * (1 + 1e-6)


def test_krr_poly_keeps_the_tree_and_lowers_the_held_out_error_below_the_sequential_fit():
    res, joint = train("krr_enriched"), train(("krr_enriched", {"krr_enriching": "krr-poly"}))
    for name in ("X_src", "E_cluster_abs_src", "counts_src"):  # the acceptance test saw the base fit alone
        np.testing.assert_array_equal(host(getattr(joint, name)), host(getattr(res, name)))
    assert held_out_error(joint) < held_out_error(res)
    art_res = train_art(("krr_enriched", {"krr_enriching": "sequential", "base": "quadratic_lsq"}))
    art_joint = train_art(("krr_enriched", {"base": "quadratic_lsq"}))  # ART's default
    np.testing.assert_array_equal(host(art_joint.routing.arrays()["normal"]), host(art_res.routing.arrays()["normal"]))
    assert held_out_error(art_joint) < held_out_error(art_res)


def test_the_krr_poly_fallback_keeps_the_base_fit_on_leaves_with_no_active_output():
    data, params = jump_leaves(K=6)
    model = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, max_center_fraction=0.1,
                             krr_enriching="krr-poly")  # fmt: skip
    final = model.finalize(data, params)
    active = host(final["krr_active"])[:, 0]
    assert np.all(host(final["krr_max_abs_after"]) <= host(final["krr_max_abs_before"]))
    for name in ("coef", "radius"):
        np.testing.assert_array_equal(host(final[name])[~active], host(params[name])[~active])
    assert not np.array_equal(host(final["coef"])[active], host(params["coef"])[active])


def test_krr_poly_needs_a_least_squares_base_model():
    with pytest.raises(ValueError, match="least-squares base"):
        KRREnrichedModel(base="taylor", krr_enriching="krr-poly")
    taylor = ("krr_enriched", {"krr_enriching": "krr-poly"})
    with pytest.raises(ValueError, match="least-squares base"):  # a Taylor mode's base is never replaced silently
        TrainingConfig(atol=0.1, mode=SurrogateMode.TAYLOR_COV_HESS, local_model=taylor).components()
    afinni = TrainingConfig(atol=0.1, mode=SurrogateMode.TAYLOR_COV_HESS, local_model="krr_enriched").components().local_model
    assert afinni.base.name == "taylor" and afinni.krr_enriching == "sequential"
    s = train(("krr_enriched", {"krr_enriching": "krr-poly"}))
    loaded = AdaptiveSurrogate.load_model(s.save_model(Path(tempfile.mkdtemp()) / "joint"))
    np.testing.assert_array_equal(host(loaded.predict(xp.asarray(X_QUERY))[0]), host(s.predict(xp.asarray(X_QUERY))[0]))


def greedy_pivoted_cholesky(K, first, tol, cap):
    """Dense reference: pivots, factor and residual variances of one leaf's kernel matrix ``K``."""
    n = len(K)
    Psi, resid, pivots = np.zeros((n, 0)), np.ones(n), []
    s = first
    while len(pivots) < cap and resid.sum() > tol:
        col = (K[:, s] - Psi @ Psi[s]) / np.sqrt(resid[s])
        Psi, pivots = np.c_[Psi, col], pivots + [s]
        resid = np.maximum(resid - col**2, 0.0)
        resid[s] = 0.0
        s = int(np.argmax(resid))
    return np.array(pivots), Psi, resid


@pytest.mark.parametrize("tol, cap", [(1e-2, 40), (1e-10, 15)])
def test_the_pivoted_cholesky_matches_a_dense_greedy_factorization(tol, cap):
    data, _ = jump_leaves(K=3)
    kern = KRR_KERNELS["matern52"]
    W = np.linalg.cholesky(host(data.trust_matrix)).transpose(0, 2, 1)  # W^T W = T
    labels, starts, counts = host(data.labels), host(data.starts), host(data.counts)
    Z = np.einsum("nab,nb->na", W[labels], host(data.X))
    first = starts + np.array([3, 0, 7])
    Psi, pivots, rank = (host(v) for v in _pivoted_cholesky(xp.asarray(Z), xp.asarray(first), data.labels, data.starts, kern,
                                                             xp.full(3, tol), xp.full(3, cap), 40))  # fmt: skip
    for k in range(3):
        rows = slice(starts[k], starts[k] + counts[k])
        K = host(kern(xp.asarray(np.sum((Z[rows, None] - Z[rows]) ** 2, axis=2))))
        ref_piv, ref_psi, ref_resid = greedy_pivoted_cholesky(K, first[k] - starts[k], tol, cap)
        r = int(rank[k])
        assert r == len(ref_piv) and r <= cap and (r == cap or ref_resid.sum() <= tol)
        np.testing.assert_array_equal(pivots[k, :r] - starts[k], ref_piv)
        np.testing.assert_allclose(Psi[rows, :r], ref_psi, atol=1e-9)
        assert not np.any(Psi[rows, r:]) and np.all(pivots[k, r:] == starts[k])
        # The pivots' columns of K are reproduced exactly (up to round-off): Psi Psi^T[:, S] = K[:, S].
        np.testing.assert_allclose(Psi[rows, :r] @ Psi[pivots[k, :r], :r].T, K[:, ref_piv], atol=1e-9)


def test_a_leafs_fit_does_not_depend_on_the_other_leaves_of_the_batch():
    from src.components.local_models import ClusterFitData

    data, params = jump_leaves(K=3)
    model = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, krr_enriching="krr-poly")
    with pytest.raises(ValueError, match="krr_enriching"):  # no plan default outside TrainingConfig
        KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200).finalize(data, params)
    full = model.finalize(data, params)
    n = int(host(data.counts)[0])
    rows = slice(n, 2 * n)  # the middle leaf alone
    alone = ClusterFitData(X=data.X[rows], F=data.F[rows], G=None, labels=data.labels[rows] - 1, starts=data.starts[:1],
                           counts=data.counts[1:2], centroids=data.centroids[1:2], f_c=data.f_c[1:2], g_c=None,
                           trust_matrix=data.trust_matrix[1:2])  # fmt: skip
    one = model.finalize(alone, {k: v[1:2] for k, v in params.items()})
    for name in ("krr_alpha", "krr_centers", "krr_rank", "krr_active", "coef"):
        np.testing.assert_array_equal(host(one[name])[0], host(full[name])[1])


def test_the_nystrom_solve_gives_the_restricted_krr_coefficients_of_its_centres():
    """alpha from (Psi^T Psi + lambda I) beta = Psi^T r, alpha = L^-T beta, against (Phi^T Phi + lambda K_zz) alpha = Phi^T r."""
    data, params = jump_leaves(K=3)
    model = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, fallback=False,
                             krr_enriching="sequential")  # fmt: skip
    final = model.finalize(data, params)
    kern = KRR_KERNELS[model.kernel]
    X, labels = host(data.X), host(data.labels)
    resid = host(data.F - model.base.evaluate({**params, "centroids": data.centroids}, data.X, data.labels))[:, 0]
    for k in range(3):
        rows, r = labels == k, int(host(final["krr_rank"])[k])
        W, C = host(final["krr_whiten"])[k], host(final["krr_centers"])[k, :r]
        Phi = host(kern(xp.asarray(np.sum(((X[rows] @ W.T)[:, None] - C) ** 2, axis=2))))
        Kzz = host(kern(xp.asarray(np.sum((C[:, None] - C) ** 2, axis=2))))
        # The same minimizer of |Phi alpha - r|^2 + lambda alpha^T K_zz alpha as an augmented least-squares
        # problem: its normal equations square a condition number up to the 1e12 target, so they would
        # lose the digits this compares.
        lam, R = host(final["krr_lambda"])[k], np.linalg.cholesky(Kzz).T
        A = np.r_[Phi, np.sqrt(lam) * R]
        ref = np.linalg.lstsq(A, np.r_[resid[rows], np.zeros(r)], rcond=None)[0]
        alpha = host(final["krr_alpha"])[k, :r, 0]

        def objective(a, Phi=Phi, r=resid[rows], lam=lam, Kzz=Kzz):
            return np.sum((Phi @ a - r) ** 2) + lam * a @ Kzz @ a

        # lambda bounds the condition number at 1e12, so both solutions are good to about 1e-12 x 1e4 relative
        assert objective(alpha) <= objective(ref) * (1 + 1e-7)
        # evaluating Phi alpha rounds at about eps sum |alpha|, which the small pivots make large
        np.testing.assert_allclose(Phi @ alpha, Phi @ ref, rtol=0, atol=1e-7 * np.abs(resid).max() + 1e-15 * np.abs(alpha).sum())


@pytest.mark.parametrize("kernel", sorted(KRR_KERNELS))
def test_each_leafs_lambda_sets_the_condition_number_from_the_largest_eigenvalue_of_its_kernel_matrix(kernel):
    from src.components.local_models import _KRR_CONDITION_TARGET

    data, params = jump_leaves(K=3)
    final = KRREnrichedModel(base=("quadratic_lsq", {"fit": "lstsq"}), points_per_leaf=200, kernel=kernel,
                             krr_enriching="sequential").finalize(data, params)  # fmt: skip
    W, labels, X = host(final["krr_whiten"]), host(data.labels), host(data.X)
    kern = KRR_KERNELS[kernel]
    for k in range(3):
        Z = X[labels == k] @ W[k].T
        mu = np.linalg.eigvalsh(host(kern(xp.asarray(np.sum((Z[:, None] - Z) ** 2, axis=2)))))[-1]
        est = host(final["krr_lambda"])[k] * _KRR_CONDITION_TARGET
        # power iteration on K itself from the ones vector: an underestimate that has converged
        assert est <= mu * (1 + 1e-12) and est == pytest.approx(mu, rel=1e-8)
