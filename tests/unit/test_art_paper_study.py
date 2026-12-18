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
    assert len(keys) == len(set(keys)) == sum(len(f.dims) * len(f.tolerances) * len(spec.SEEDS) for f in spec.FUNCTIONS.values())
    assert {c.d for c in cases if "convergence" in c.experiments} == {spec.CONVERGENCE_D}
    assert all("dimension" in c.experiments for c in cases)
    order = sorted(cases, key=spec.cost_order)
    assert all(c.seed == 0 for c in order[:12]) and order[0].d == 2 and order[0].tol == max(spec.FUNCTIONS[order[0].function].tolerances)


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
    assert all(c.ranks == spec.RANKS[c.function][c.d] for c in spec.cases())
    assert {c.ranks for c in spec.cases() if c.function == "gaussian_mixture"} == {16}
