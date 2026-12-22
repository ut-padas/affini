"""The ART paper's study: its specification, one case end to end, the tables, and the training-point sample."""

import copy
import csv
import json

import numpy as np

from studies.art_paper import collect, run, spec
from studies.art_paper.case import (
    SystematicSample,
    merge_samples,
    run_case,
    thin_for_merge,
)


def test_the_specification_has_every_case_once_with_its_experiments():
    cases = spec.cases()
    keys = [c.key for c in cases]
    second = sum(len(f.dims) * len(f.tolerances) * len(spec.SEEDS) for f in spec.FUNCTIONS.values())
    third = sum(len(d) * len(t) * len(m) for d, t, m in spec.STRUCTURE.values()) * len(spec.SEEDS)
    third += sum(len(d) * len(spec.STRUCTURE[f][1]) for f, d in spec.STRUCTURE_HIGH_D.items()) * len(spec.SEEDS)
    fourth = sum(len(dims) * len(tols) for blocks in spec.ORDER.values() for dims, tols in blocks) * len(spec.DEVICE_METHODS) * len(spec.SEEDS)
    shared = [c for c in cases if {"device", "structure"} <= set(c.experiments)]  # Experiment 2's device runs that Experiment 3 also makes
    assert len(keys) == len(set(keys)) == second * (1 + len(spec.DEVICE_METHODS)) + third - len(shared) + fourth
    order = [c for c in cases if "order" in c.experiments]
    assert {(c.method, c.ranks) for c in order} == {(m, 1) for m in spec.DEVICE_METHODS} and {c.function for c in order} == set(spec.FUNCTIONS)
    assert not any({"dimension", "structure"} & set(c.experiments) for c in order)  # no case another experiment already has
    both = {(f, d, t) for f, (dims, tols, _) in spec.STRUCTURE.items() for d in dims for t in tols}
    both |= {(f, d, t) for f, dims in spec.STRUCTURE_HIGH_D.items() for d in dims for t in spec.STRUCTURE[f][1]}
    expected = {(f, d, t, m) for f, fn in spec.FUNCTIONS.items() for d in fn.dims for t in fn.tolerances
                for m in spec.DEVICE_METHODS if (f, d, t) in both}  # fmt: skip
    assert {(c.function, c.d, c.tol, c.method) for c in shared} == expected and expected
    assert {c.d for c in cases if "convergence" in c.experiments} == {spec.CONVERGENCE_D}
    assert all(("dimension" in c.experiments) != ("structure" in c.experiments) for c in cases if c not in shared and c not in order)
    assert {c.method for c in cases if "dimension" in c.experiments and "device" not in c.experiments} == {"art_quadratic"}
    assert {(c.method, c.ranks) for c in cases if "device" in c.experiments} == {(m, 1) for m in spec.DEVICE_METHODS}
    assert {(c.method, c.ranks) for c in cases if "structure" in c.experiments} == {(m, 1) for m in spec.METHODS}
    cases = [c for c in cases if "dimension" in c.experiments]
    by_cost = sorted(cases, key=spec.cost_order)
    assert all(c.seed == 0 for c in by_cost[:12]) and by_cost[0].d == 2 and by_cost[0].tol == max(spec.FUNCTIONS[by_cost[0].function].tolerances)


def test_the_training_sample_keeps_every_stride_th_row_over_uneven_batches():
    sample = SystematicSample(rows=50)
    rows = np.arange(1000.0)[:, None]
    for a, b in ((0, 7), (7, 130), (130, 131), (131, 1000)):
        sample.add(rows[a:b])
    assert sample.seen == 1000 and np.array_equal(sample.points()[:, 0], np.arange(0, 1000, sample.stride))


def test_merged_rank_samples_keep_every_stride_th_row_of_every_rank():
    streams = [np.arange(1000.0)[:, None], np.arange(5000.0, 5300.0)[:, None], np.empty((0, 1))]
    samples = [SystematicSample(rows=60) for _ in streams]
    for sample, rows in zip(samples, streams, strict=True):
        if len(rows):
            sample.add(rows)
    for rows in (10_000, 60):  # every rank's sample fits, or the merge has to thin further
        merged = merge_samples(samples, rows=rows)
        assert merged.stride >= max(s.stride for s in samples) and merged.seen == 1300 and len(merged.points()) <= rows
        expect = np.concatenate([stream[:: merged.stride, 0] for stream in streams if len(stream)])
        assert np.array_equal(merged.points()[:, 0], expect)


def test_samples_thinned_on_their_ranks_merge_to_the_same_rows_and_send_at_most_rows():
    streams = [np.arange(1000.0)[:, None], np.arange(5000.0, 5300.0)[:, None], np.empty((0, 1))]
    for rows in (10_000, 60):
        samples = [SystematicSample(rows=rows) for _ in streams]
        for sample, stream in zip(samples, streams, strict=True):
            if len(stream):
                sample.add(stream)
        expect = merge_samples(copy.deepcopy(samples), rows=rows)
        sizes = [(s.stride, sum(len(x) for x in s.kept)) for s in samples]
        for sample in samples:
            thin_for_merge(sample, sizes)
        assert sum(len(x) for s in samples for x in s.kept) <= rows
        merged = merge_samples(samples, rows=rows)
        assert merged.stride == expect.stride and np.array_equal(merged.points(), expect.points())


def test_a_case_trains_from_no_sample_and_its_training_points_pass_the_tolerance(tmp_path):
    case = spec.Case("rosenbrock", 2, 0.5, 0, experiments=("dimension",))
    r = run_case(case.as_dict(), tmp_path / "cases" / f"{case.key}.json", n_test=2000)
    assert r["status"] == "done" and r["art"]["terminal_reasons"]["accepted"] == r["leaves"]
    # every training point lies in an accepted leaf, which passed the pointwise test on it
    assert r["train"]["max"] < case.tol and r["train"]["n"] == r["training_points"] <= r["queries"]
    assert r["test"]["n"] == 2000 and r["provenance"]["commit"]
    collect.main(["--results", str(tmp_path)])
    with (tmp_path / "data" / "tables" / "dimension.csv").open() as fh:
        (row,) = list(csv.DictReader(fh))
    assert row["d"] == "2" and row["queries.seeds"] == "1" and float(row["test_q95"]) > 0
    assert "\\artscientific" in (tmp_path / "data" / "tables" / "dimension.tex").read_text()
    assert json.loads((tmp_path / "data" / "provenance.json").read_text())[0]["cases"] == 1


def test_the_runner_launches_every_case_on_its_ranks_with_one_cpu_thread_each(tmp_path):
    case = spec.cases()[0]
    machine = {"device": "gpu", "distributed_device": "cpu", "mpi_launcher": ["mpiexec"], "max_ranks": 144,
               "case_timeout_h": 1.0, "host_memory_gib": 10.0}  # fmt: skip
    cmd, env = run.runner.command(run.STUDY, case, machine, tmp_path / "x.json")
    assert env["SURROGATE_DEVICE"] == "cpu" and env["OMP_NUM_THREADS"] == "1" and "studies.art_paper.case" in cmd
    assert cmd[:3] == ["mpiexec", "-n", str(spec.RANKS[case.function][case.d])] and env["SURROGATE_MPI"] == "on"
    assert case.key.endswith(f"_r{spec.RANKS[case.function][case.d]}")
    second = [c for c in spec.cases() if "dimension" in c.experiments and "device" not in c.experiments]
    assert all(c.ranks == spec.RANKS[c.function][c.d] for c in second)
    assert {c.ranks for c in second if c.function == "gaussian_mixture"} == {16}
    # Experiment 2's device and order cases and Experiment 3's: one process on the machine's device
    for tag in ("device", "structure", "order"):
        case = next(c for c in spec.cases() if tag in c.experiments)
        cmd, env = run.runner.command(run.STUDY, case, machine, tmp_path / "y.json")
        assert env["SURROGATE_DEVICE"] == "gpu" and env["SURROGATE_MPI"] == "off" and cmd[0] != "mpiexec"


def test_ridge_functions_have_their_active_subspace_and_a_minimum_of_one():
    from studies.art_paper.case import active_basis, functions

    for name in ("wave", "crease", "gaussian_ridge", "curved_ridge"):
        B = active_basis(name, 8)
        np.testing.assert_allclose(B @ B.T, np.eye(B.shape[0]), atol=1e-12)
        f = functions(name)
        X = np.random.default_rng(0).uniform(-1, 1, (500, 8))
        moved = X + np.random.default_rng(1).normal(size=(500, 8)) @ (np.eye(8) - B.T @ B) * 0.01  # orthogonal to B
        np.testing.assert_allclose(f(moved), f(X), rtol=1e-12)
        assert float(f(X).min()) >= 1.0
    assert float(functions("crease")(np.zeros((1, 8)))[0, 0]) == 1.0


def test_every_study_function_is_at_least_its_shifted_minimum():
    from studies.art_paper.case import functions

    for name, fn in spec.FUNCTIONS.items():
        values = functions(name)(np.random.default_rng(0).uniform(*fn.domain, (2000, 3)))
        assert values.shape == (2000, 1) and values.min() >= spec.SHIFTED_MINIMUM
    assert float(functions("rastrigin")(np.zeros((1, 3)))[0, 0]) == 1.0
    np.testing.assert_allclose(functions("dixon_price")(np.array([[1.0, 2**-0.5, 2**-0.75]])), 1.0)


def test_the_near_ridge_is_the_wave_plus_a_quadratic_off_its_direction_with_mean_delta():
    from studies.art_paper.case import active_basis, functions

    X = np.random.default_rng(0).uniform(-1, 1, (200_000, 8))
    q = active_basis("near_ridge", 8)
    off = functions("near_ridge")(X) - functions("wave")(X)
    np.testing.assert_allclose(off.mean(), spec.NEAR_RIDGE_DELTA, rtol=0.01)
    along = X[:5] + np.linspace(0.1, 0.5, 5)[:, None] * q  # moving along q changes only the wave
    np.testing.assert_allclose(functions("near_ridge")(along) - functions("wave")(along), off[:5], rtol=1e-12)
