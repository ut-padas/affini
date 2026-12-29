"""Both algorithm plans satisfy the contract the refinement loop relies on (src/core/plan.py)."""

import dataclasses
import inspect

import numpy as np
import pytest

from src import xp
from src.afinni import AFINNIPlan
from src.art import ARTPlan, Domain, Roots
from src.config import ARTSettings, TrainingConfig
from src.core.clusters import ClusterBatch
from src.core.evaluation import Evaluator
from src.core.plan import Plan
from src.surrogate import AdaptiveSurrogate
from tests._helpers import host


def _plans():
    afinni = AFINNIPlan(TrainingConfig(atol=0.1), 2, 1, rank=0)
    cfg = TrainingConfig(atol=0.1, algorithm="art", domain=([0.0, 0.0], [1.0, 1.0]), art=ARTSettings(sample_multiplier=10))
    art = ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
    return {"afinni": afinni, "art": art}


@pytest.mark.parametrize("name", ["afinni", "art"])
def test_plan_provides_every_member_of_the_contract(name):
    plan = _plans()[name]
    for member in Plan.__annotations__:
        assert hasattr(plan, member), member
    for member, spec in vars(Plan).items():
        if callable(spec) and not member.startswith("_"):
            assert callable(getattr(plan, member, None)), member
            expected = list(inspect.signature(spec).parameters)[1:]
            assert list(inspect.signature(getattr(plan, member)).parameters)[: len(expected)] == expected, member


@pytest.mark.parametrize("name", ["afinni", "art"])
def test_batch_ends_cover_the_queue_once_in_order_and_are_never_empty(name):
    plan = _plans()[name]
    counts = np.array([5, 40, 3, 3, 120, 7, 7, 7, 1])
    cumsum = np.cumsum(plan.work_sizes(counts))
    start, index, ends = 0, 0, []
    while start < len(counts):
        end = plan.batch_end(cumsum, start, index, 50)
        assert start < end <= len(counts)
        ends.append(end)
        start, index = end, index + 1
    assert ends[-1] == len(counts)


def test_afinni_batch_grid_admits_the_crossing_cluster_and_reanchors_behind_the_grid():
    """AFINNI's rule: a batch ends after the cluster that crosses (index + 1) * batch_size."""
    plan = AFINNIPlan(TrainingConfig(atol=0.1), 2, 1, rank=0)
    cumsum = np.cumsum([30, 30, 200, 10, 10])  # 30, 60, 260, 270, 280
    assert plan.batch_end(cumsum, 0, 0, 50) == 2  # 60 crosses 50: the crossing cluster joins
    assert plan.batch_end(cumsum, 2, 1, 50) == 3  # the oversized cluster crosses 100 alone
    # Grid line 150 is already behind cluster 3: it goes alone and the grid moves to 270 - 150.
    assert plan.batch_end(cumsum, 3, 2, 50) == 4
    assert plan.batch_end(cumsum, 4, 3, 50) == 5
    assert plan.batch_end(cumsum, 0, 0, 50) == 2  # a new level's first batch resets the anchor


def test_art_batches_hold_whole_nodes_within_the_batch_size():
    plan = _plans()["art"]
    queue = ClusterBatch(np.zeros((0, 2)), np.zeros((0, 1)), None, np.zeros(4, dtype=np.int64))
    work = plan.work_sizes(queue.counts)
    cumsum = np.cumsum(work)
    end = plan.batch_end(cumsum, 0, 0, int(2 * work[0]))
    assert end == 2 and cumsum[end - 1] <= 2 * work[0]


def test_afinni_batch_releases_its_points_before_splitting():
    """Augmentation and splitting hold a batch's peak memory, so the batch's own points must be gone by then."""
    import contextlib
    import dataclasses
    import weakref

    from src import xp
    from src.core.clusters import ClusterQueueBuilder, ColumnBuffer
    from src.core.evaluation import Evaluator
    from src.core.plan import DeviceBatch

    config = TrainingConfig(atol=1e-4, rtol=1e-4, min_pts_per_cluster=8)
    plan = AFINNIPlan(config, 2, 1, rank=0)
    counts = np.full(4, 30, dtype=np.int64)
    X = xp.asarray(np.random.default_rng(0).uniform(-1, 1, (int(counts.sum()), 2)))
    alive = weakref.ref(X)
    real = config.components().split_strategy
    seen = []

    class Spy:
        name = real.name

        def split(self, data):
            seen.append(alive() is None)
            return real.split(data)

    components = dataclasses.replace(config.components(), split_strategy=Spy())
    evaluator = Evaluator(f_fn=lambda x: xp.sin(4 * x[:, :1]) * xp.cos(3 * x[:, 1:]))
    batch = DeviceBatch(
        X=X, F=evaluator(X)[0], G=None, counts=xp.asarray(counts), starts=xp.asarray(np.r_[0, np.cumsum(counts)[:-1]]),
        queue=ClusterBatch(np.zeros((0, 2)), np.zeros((0, 1)), None, counts), cut=slice(0, 4), level=0, index=0,
        n_batches=1, progress=lambda: None,
    )  # fmt: skip
    del X
    stats = plan.process_batch(
        batch, components=components, evaluator=evaluator,
        accepted=ColumnBuffer(plan.leaf_columns(components.local_model), capacity=8), splits=None,
        next_level=ClusterQueueBuilder(2, 1, has_g=False, capacity_pts=1024, capacity_clusters=16),
        timer=lambda key: contextlib.nullcontext(),
    )  # fmt: skip
    assert stats["rejected"] == 4 and seen == [True]


def test_afinni_augments_every_batch_from_its_own_stream(monkeypatch):
    """A seed summed from level and batch would repeat: (level 0, batch 1) and (level 1, batch 0) drew one stream."""
    import src.afinni.plan as afinni_plan
    from src import to_host, xp
    from tests._helpers import train_surrogate

    real, draws = afinni_plan.augment_clusters, []

    def spy(*args, **kwargs):
        draws.append(tuple(np.asarray(to_host(args[7].random(4)))))  # args[7] is the batch's generator
        return real(*args, **kwargs)

    monkeypatch.setattr(afinni_plan, "augment_clusters", spy)
    X = np.random.default_rng(0).uniform(-1, 1, (400, 2))
    train_surrogate(X, f_fn=lambda x: xp.sin(4 * x[:, :1]) * xp.cos(3 * x[:, 1:]), atol=1e-3, rtol=1e-3,
                    min_pts_per_cluster=8, num_initial_clusters=8, batch_size=60, max_levels=4)  # fmt: skip
    assert len(draws) >= 4 and len(set(draws)) == len(draws)


@pytest.mark.parametrize("leaf,search,expected", [
    ("quadratic_lsq", "soft", (10, 200, 40, 0.3, "whitened", True)),
    ("quadratic_lsq", "bins", (10, 200, 40, 0.3, "raw", True)),
    ("quadratic_lsq", "gap", (10, 200, 40, 0.3, "raw", False)),
    (None, "soft", (50, 0, 200, 0.1, "whitened", False)),
])  # fmt: skip
def test_unset_art_settings_take_their_leaf_models_defaults(leaf, search, expected):
    names = ("sample_multiplier", "min_node_points", "soft_iters", "soft_temperature", "soft_coordinates", "moment_directions")
    cfg = TrainingConfig(atol=0.1, algorithm="art", domain=([0.0], [1.0]), local_model=leaf, art={"split_search": search})
    used = cfg.resolved_art()
    assert tuple(getattr(used, n) for n in names) == expected
    assert cfg.to_dict()["art"] == dataclasses.asdict(used)
    assert all(getattr(cfg.art, n) is None for n in names)
    # Every field given is kept, whatever the leaf model.
    given = dict(zip(names, (7, 90, 3, 0.2, "raw", False), strict=True))
    kept = dataclasses.replace(cfg, art=ARTSettings(split_search=search, **given)).resolved_art()
    assert {n: getattr(kept, n) for n in names} == given


@pytest.mark.parametrize("leaf,d,art,expected", [
    ("quadratic_lsq", 2, None, 200),  # 10 p = 60
    ("quadratic_lsq", 4, None, 200),  # 10 p = 150
    ("quadratic_lsq", 5, None, 210),  # 10 p
    ("quadratic_lsq", 2, {"sample_multiplier": 10}, 60),  # a given multiplier sets the size alone
    ("quadratic_lsq", 2, {"sample_multiplier": 10, "min_node_points": 500}, 500),
    ("quadratic_lsq", 2, {"min_node_points": 0}, 60),
    (None, 2, None, 150),  # affine leaves: 50 p, no minimum
])  # fmt: skip
def test_a_node_takes_the_larger_of_the_multiplier_and_the_minimum(leaf, d, art, expected):
    cfg = TrainingConfig(atol=0.1, algorithm="art", domain=([0.0] * d, [1.0] * d), local_model=leaf, art=art)

    def points(config):
        return ARTPlan(config, d, 1, Domain(np.zeros(d), np.ones(d)), Roots.build("box", d, 1)).n_target

    assert points(cfg) == expected
    # The settings a model records give the same nodes when they are passed back.
    assert points(dataclasses.replace(cfg, art=cfg.to_dict()["art"])) == expected


def test_numpy_integers_in_the_settings_train_the_same_tree():
    """An unsigned NumPy integer would turn the plan's int64 counts into floats, which cannot index."""
    def leaves(integer):
        art = ARTSettings(min_node_points=integer(300), min_side_points=integer(2), validation_samples=integer(3))
        assert type(art.min_node_points) is int
        s = AdaptiveSurrogate()
        s.train(np.empty((0, 2)), TrainingConfig(algorithm="art", domain=([-1] * 2, [1] * 2), rtol=0.1, atol=0.1, local_model="quadratic_lsq",
                                                 art=art), Evaluator(f_fn=lambda x: xp.sin(5 * x[:, 0]) + x[:, 1] ** 2))  # fmt: skip
        return host(s.X_src)

    np.testing.assert_array_equal(leaves(np.uint64), leaves(int))


@pytest.mark.parametrize("value", [-1, 2.5, True])
def test_an_invalid_minimum_is_refused(value):
    with pytest.raises(ValueError, match="min_node_points"):
        ARTSettings(min_node_points=value)


def test_replacing_the_leaf_model_changes_the_unset_defaults():
    affine = TrainingConfig(atol=0.1, algorithm="art", domain=([0.0], [1.0]))
    affine.components()  # resolved once: the copy resolves its own
    assert affine.resolved_art().sample_multiplier == 50
    assert dataclasses.replace(affine, local_model="quadratic_lsq").resolved_art().sample_multiplier == 10
    assert TrainingConfig(atol=0.1).resolved_art() is None


def test_unset_defaults_are_logged_once_and_only_when_unset(monkeypatch, caplog):
    monkeypatch.setattr("src.art.plan._defaults_noted", False)
    explicit = ARTSettings(sample_multiplier=10, soft_iters=5, soft_temperature=0.3, soft_coordinates="raw",
                           moment_directions=False)  # fmt: skip

    def build(art):
        cfg = TrainingConfig(atol=0.1, algorithm="art", domain=([0.0] * 2, [1.0] * 2), art=art)
        ARTPlan(cfg, 2, 1, Domain(np.zeros(2), np.ones(2)), Roots.build("box", 2, 1))
        return [r.getMessage() for r in caplog.records if "depend on the leaf model" in r.getMessage()]

    assert build(explicit) == []
    messages = build(ARTSettings(sample_multiplier=10))
    assert len(messages) == 1 and "soft_iters=200" in messages[0] and "leaf model: sample_multiplier" not in messages[0]
    assert build(None) == messages
