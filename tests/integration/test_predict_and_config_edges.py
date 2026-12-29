"""Edge cases of prediction and early validation of the configuration."""

import json

import numpy as np
import pytest

from src import xp
from src.components.modes import SurrogateMode
from src.config import TrainingConfig
from src.core.evaluation import Evaluator
from src.surrogate import AdaptiveSurrogate
from tests._helpers import assert_backend_equal, host, train_surrogate

rng = np.random.default_rng(9)
X = rng.uniform(-1, 1, (2_000, 2))


def f(x):
    return xp.stack((1 + x[:, 0] ** 2 + 2 * x[:, 1] ** 2, x[:, 0] - x[:, 1]), axis=1)


@pytest.fixture(scope="module")
def surrogate():
    s = AdaptiveSurrogate()
    train_surrogate(
        X, s, f_fn=f, atol=0.05, rtol=0.05, error_metric="Linf",
        num_initial_clusters=4, min_pts_per_cluster=32, use_work_stealing=False,
    )  # fmt: skip
    return s


def test_zero_queries(surrogate):
    pred, mask = surrogate.predict(xp.empty((0, 2)), k_nn=4)
    assert host(pred).shape == (0, 2) and host(mask).shape == (0,)


def test_one_query_matches_the_batched_result(surrogate):
    Q = rng.uniform(-1, 1, (50, 2))
    pred_all, mask_all = surrogate.predict(xp.asarray(Q), k_nn=4)
    pred_one, mask_one = surrogate.predict(xp.asarray(Q[7:8]), k_nn=4)
    assert_backend_equal(pred_one, host(pred_all)[7:8])
    assert host(mask_one)[0] == host(mask_all)[7]


def test_batch_size_does_not_change_predictions(surrogate):
    Q = xp.asarray(rng.uniform(-1, 1, (101, 2)))
    a = surrogate.predict(Q, k_nn=4, batch_size=5000)
    b = surrogate.predict(Q, k_nn=4, batch_size=1)
    c = surrogate.predict(Q, k_nn=4, batch_size=13)
    for other in (b, c):
        assert_backend_equal(other[0], a[0])
        np.testing.assert_array_equal(host(other[1]), host(a[1]))


def test_default_knn_chunks_bound_the_trust_matrix_gather(monkeypatch, surrogate):
    import src.surrogate.model as model

    with monkeypatch.context() as m:
        m.setattr(model, "IS_CUPY_BACKEND", False)
        assert model.knn_chunk_size(10, 2) == 5000 and model.knn_chunk_size(10, 73) == 5000
        m.setattr(model, "IS_CUPY_BACKEND", True)
        assert model.knn_chunk_size(10, 2) == 50_000 and model.knn_chunk_size(10, 23) == 50_000
        assert model.knn_chunk_size(10, 24) == (2 << 30) // (8 * 10 * 24 * 24)  # the gather's limit from here on
    assert model.knn_chunk_size(50, 100) == (2 << 30) // (8 * 50 * 100 * 100)
    assert model.knn_chunk_size(10, 100, preferred=50_000) == (2 << 30) // (8 * 10 * 100 * 100)
    # Many outputs: five leaves of 512 affine outputs in d = 10 outweigh fifty 10 x 10 trust matrices.
    leaf = {"centroids": np.empty((1, 10)), "f": np.empty((1, 512)), "A_fit": np.empty((1, 512, 10)), "b_fit": np.empty((1, 512))}
    row = 10 + 512 + 5120 + 512
    assert model.knn_chunk_size(50, 10, k_nn=5, leaf_params=leaf) == (2 << 30) // (8 * 4 * 5 * row)
    assert model.knn_chunk_size(10, 10, k_nn=1, leaf_params={"b_fit": np.empty((1, 1))}) == model.knn_chunk_size(10, 10)
    Q = xp.asarray(rng.uniform(-1, 1, (101, 2)))
    whole = surrogate.predict(Q, coarse_factor=40)
    sizes = []
    original = model.knn_chunk_size

    def recording(*args, **kwargs):
        sizes.append(original(*args, **kwargs))
        return sizes[-1]

    monkeypatch.setattr(model, "knn_chunk_size", recording)
    k_coarse = min(40, surrogate.N_src)  # k_nn * coarse_factor, clipped to the leaves
    monkeypatch.setattr(model, "KNN_GATHER_BYTES", 8 * k_coarse * 2 * 2 * 7)  # 7 queries
    chunked = surrogate.predict(Q, coarse_factor=40)
    assert sizes == [7]
    assert_backend_equal(chunked[0], whole[0])
    np.testing.assert_array_equal(host(chunked[1]), host(whole[1]))
    np.testing.assert_array_equal(host(surrogate.filter_unguaranteed_local(Q, k_coarse=k_coarse)), host(whole[1]))
    # Prediction sizes its chunk with this model's own columns and neighbours, once those are the larger gather.
    row = sum(int(np.prod(v.shape[1:])) for v in surrogate.model_params().values())
    k = min(8, surrogate.N_src)
    assert 4 * k * row > min(64, surrogate.N_src) * 2 * 2
    monkeypatch.setattr(model, "KNN_GATHER_BYTES", 8 * 4 * k * row * 7)
    sizes.clear()
    blended, reference = surrogate.predict(Q, k_nn=8, coarse_factor=8), surrogate.predict(Q, k_nn=8, coarse_factor=8, batch_size=101)
    assert sizes == [7]
    assert_backend_equal(blended[0], reference[0])


@pytest.mark.parametrize(("local_model", "leaf_row"), [("affine_lsq", 3 + 2 + 2 * 3 + 2), ("quadratic_lsq", 3 + 2 + 2 * 10 + 1)])
def test_default_route_chunks_follow_the_leaf_size_and_keep_every_bit(monkeypatch, local_model, leaf_row):
    """On the GPU the routed chunk comes from the memory one query needs; predictions do not depend on it."""
    import src.surrogate.model as model

    def g(x):  # d = 3, two outputs; a leaf row holds the centre, f there and the model's own columns
        return xp.stack((xp.sin(3 * x[:, 0]) * x[:, 1], x[:, 2] ** 3 + x[:, 0]), axis=1)

    art = AdaptiveSurrogate()
    art.train(np.empty((0, 3)), TrainingConfig(algorithm="art", domain=([-1] * 3, [1] * 3), atol=0.1, rtol=0.1,
                                               local_model=local_model, max_levels=20), Evaluator(f_fn=g))  # fmt: skip
    assert art.N_src > 1
    params = art.model_params()
    monkeypatch.setattr(model, "IS_CUPY_BACKEND", False)
    assert model.route_chunk_size(params, 3) == model.ROUTE_CHUNK_CPU
    monkeypatch.setattr(model, "IS_CUPY_BACKEND", True)
    assert model.route_chunk_size(params, 3) == model.ROUTE_CHUNK_GPU_MAX  # low d: the cap, not the memory
    per_query = 8 * (4 * leaf_row + 6 * 3)
    monkeypatch.setattr(model, "ROUTE_GATHER_BYTES", 7 * per_query)
    assert model.route_chunk_size(params, 3) == 7
    monkeypatch.setattr(model, "ROUTE_GATHER_BYTES", 1)
    assert model.route_chunk_size(params, 3) == 1  # never an empty chunk

    monkeypatch.setattr(model, "ROUTE_GATHER_BYTES", 7 * per_query)
    routed = []
    route = art.routing.route
    monkeypatch.setattr(type(art.routing), "route", lambda self, q: routed.append(int(q.shape[0])) or route(q))
    Q = xp.asarray(rng.uniform(-1, 1, (101, 3)))
    by_default = art.predict_route_local(Q)
    assert routed == [7] * 14 + [3]
    routed.clear()
    whole = art.predict_route_local(Q, 1000)  # an explicit chunk size wins
    assert routed == [101]
    for got, expected in zip(by_default, whole, strict=True):
        np.testing.assert_array_equal(host(got), host(expected))
    np.testing.assert_array_equal(host(art.predict(Q)[0]), host(whole[0]))


def _brute_outside(surrogate, Q):
    C, T = host(surrogate.X_src), host(surrogate.trust_matrices_src)
    dx = Q[:, None, :] - C[None, :, :]
    d = np.einsum("qni,nij,qnj->qn", dx, T, dx)
    return d.min(axis=1) > 1.0, d


def test_the_exact_outside_flag_does_not_depend_on_the_candidates(surrogate):
    Q = rng.uniform(-1.3, 1.3, (400, 2))
    outside, d = _brute_outside(surrogate, Q)
    default = host(surrogate.predict(xp.asarray(Q), k_nn=1, coarse_factor=1)[1])
    assert default.sum() > outside.sum()  # one candidate misses containing leaves
    for coarse in (1, 3, 10):
        exact = host(surrogate.predict(xp.asarray(Q), k_nn=1, coarse_factor=coarse, exact_outside=True)[1])
        np.testing.assert_array_equal(exact, outside)
    np.testing.assert_array_equal(host(surrogate.filter_unguaranteed_local(xp.asarray(Q), k_coarse=1, exact_outside=True)), outside)


@pytest.mark.parametrize("k_nn", [1, 2])
def test_the_exact_search_takes_the_flagged_queries_a_group_at_a_time(monkeypatch, surrogate, k_nn):
    """The pairs it lists grow with the leaves that contain a query, so the number of queries per search is bounded."""
    import src.surrogate.model as model

    Q = xp.asarray(np.random.default_rng(1).uniform(-1.3, 1.3, (4000, 2)))
    calls = []
    containing = model.TrustRegionContainment.containing
    monkeypatch.setattr(model.TrustRegionContainment, "containing", lambda self, q: calls.append(int(q.shape[0])) or containing(self, q))

    def run():
        calls.clear()
        out = surrogate.predict(Q, k_nn=k_nn, coarse_factor=k_nn, batch_size=4000, exact_outside=True)
        flags = surrogate.filter_unguaranteed_local(Q, k_coarse=k_nn, batch_size=4000, exact_outside=True)
        return *out, flags, list(calls)

    *whole, one_each = run()
    monkeypatch.setattr(model, "CONTAINMENT_QUERIES", 150)
    *grouped, many = run()
    assert len(one_each) == 2 and len(many) > 4 and max(many) == 150
    assert_backend_equal(grouped[0], whole[0])
    for a, b in zip(grouped[1:], whole[1:], strict=True):
        np.testing.assert_array_equal(host(a), host(b))


@pytest.mark.parametrize("k_nn", [1, 2])
def test_the_exact_flag_changes_only_flagged_rows_and_answers_them_from_a_containing_leaf(surrogate, k_nn):
    Q = np.random.default_rng(1).uniform(-1.3, 1.3, (4000, 2))
    coarse = k_nn  # k_nn^2 candidates: few, so that the first pass misses containing leaves
    pred, mask = (host(a) for a in surrogate.predict(xp.asarray(Q), k_nn=k_nn, coarse_factor=coarse))
    pred_x, mask_x = (host(a) for a in surrogate.predict(xp.asarray(Q), k_nn=k_nn, coarse_factor=coarse, exact_outside=True))
    np.testing.assert_array_equal(pred_x[~mask], pred[~mask])  # unflagged rows keep their bits
    np.testing.assert_array_equal(mask_x[~mask], False)
    found = mask & ~mask_x
    outside, _ = _brute_outside(surrogate, Q)
    np.testing.assert_array_equal(mask_x, outside)
    # rows to answer exist only where the first pass missed a containing leaf (with k_nn^2 candidates
    # it need not: the tree, and so the misses, differ between backends)
    assert found.any() == bool((mask & ~outside).any())
    assert found.any() or k_nn > 1
    if k_nn == 1:  # answered by the containing leaf nearest in its own metric
        _, d = _brute_outside(surrogate, Q[found])
        nu = np.argmin(d, axis=1)
        own = surrogate.local_model.evaluate(surrogate.model_params(), xp.asarray(Q[found]), xp.asarray(nu[:, None]))
        np.testing.assert_allclose(pred_x[found], host(own)[:, 0], rtol=1e-12, atol=1e-12)


def test_more_neighbours_than_leaves(surrogate):
    Q = xp.asarray(rng.uniform(-1, 1, (20, 2)))
    n = surrogate.N_src
    pred, mask = surrogate.predict(Q, k_nn=n + 5, coarse_factor=n + 5)
    ref, ref_mask = surrogate.predict(Q, k_nn=n, coarse_factor=n)
    assert_backend_equal(pred, ref)
    np.testing.assert_array_equal(host(mask), host(ref_mask))


def test_k_larger_than_coarse_factor_is_rejected(surrogate):
    with pytest.raises(ValueError, match="coarse_factor"):
        surrogate.predict(xp.asarray(X[:3]), k_nn=11, coarse_factor=10)


def test_per_component_tolerances_are_used_and_must_match_the_outputs():
    s = AdaptiveSurrogate()
    opts = {"f_fn": f, "num_initial_clusters": 4, "min_pts_per_cluster": 32, "use_work_stealing": False}
    train_surrogate(X, s, atol=(0.05, 0.01), rtol=None, **opts)
    E_abs = host(s.E_cluster_abs_src)
    assert E_abs.shape == (s.N_src, 2) and np.all(E_abs < [0.05, 0.01])
    assert s.config["atol"] == (0.05, 0.01) and s.config["rtol"] is None
    with pytest.raises(ValueError, match="atol has 3 components but the function has 2 outputs"):
        train_surrogate(X, atol=(0.05, 0.05, 0.05), **opts)
    with pytest.raises(ValueError, match="Give atol, rtol or both"):
        train_surrogate(X, **opts)


def test_untrained_surrogate_refuses_to_predict():
    with pytest.raises(RuntimeError, match="not trained"):
        AdaptiveSurrogate().predict(xp.asarray(X[:3]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("atol", float("nan")),
        ("rtol", -1.0),
        ("q_reg", float("inf")),
        ("batch_size", 0),
        ("num_initial_clusters", 0),
        ("min_pts_per_cluster", 0),
        ("max_levels", -1),
        ("max_clusters_est", 0),
        ("num_initial_clusters", 2.5),
        ("batch_size", True),
    ],
)
def test_invalid_settings_fail_early(field, value):
    kw = {"mode": SurrogateMode.AFFINE_COV_HESS, "atol": 0.1, "rtol": 0.1}
    kw[field] = value
    with pytest.raises(ValueError, match=field):
        TrainingConfig(**kw)


def test_numpy_scalars_and_mode_strings_are_accepted():
    cfg = TrainingConfig(
        mode="taylor_cov_hess", atol=np.float32(0.1), rtol=np.float64(0.1),
        num_initial_clusters=np.int64(4), max_levels=np.int32(3),
    )  # fmt: skip
    assert cfg.mode is SurrogateMode.TAYLOR_COV_HESS


def test_config_defaults_match_the_former_train_defaults_and_store_paths_as_text(tmp_path):
    cfg = TrainingConfig(atol=0.1, profile_dir=tmp_path)
    assert cfg.mode is SurrogateMode.AFFINE_COV_HESS and cfg.max_clusters_est == 1_000_000
    assert cfg.profile_dir == str(tmp_path) and json.dumps(cfg.to_dict())


def test_saving_all_generated_training_data_warns():
    with pytest.warns(UserWarning, match="saved_training_data"):
        TrainingConfig(atol=0.1, save_all_gen_training_data=True)
