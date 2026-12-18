"""
Plan, run and follow the manuscript study on one machine.

    python -m studies.manuscript.run plan   --machine studies/manuscript/machines/workstation.toml
    python -m studies.manuscript.run run    --machine ... [--experiments convergence,dimension] [--only REGEX]
    python -m studies.manuscript.run status --machine ...

The runner is ``studies/common/runner.py`` (resuming, projected costs and skips, shards, failure
records); this module gives it the manuscript study's cases (spec.py), its smoke size and the options
a case is launched with. Results go to ``<results>/cases/<key>.json`` (one per case, see case.py)
and logs to ``<results>/logs/``.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studies.common import runner  # noqa: E402
from studies.common.runner import (  # noqa: E402, F401  (the study's runner API, as its tests and scripts import it)
    EXHAUSTED,
    blocked,
    decide,
    measured,
    project,
    read_result,
    result_path,
    tolerance,
    write_json,
    write_skip,
)
from studies.manuscript.spec import Case, cases, cost_order  # noqa: E402

# --smoke: the cases at this size, to check a machine end to end in minutes; its results go to their own folder.
SMOKE = {"n0": 3000, "k0": 8, "m": 40, "n_test": 5000, "tolerances_per_series": 2}


def smoke_cases(all_cases: list[Case]) -> list[Case]:
    """
    The cases at --smoke size (ranks capped at 2, iterative runs at 2 rounds), keeping the loosest
    tolerances of each series: enough for every code path and the projection. Tighter ones are left
    out because a cluster of 40 points cannot resolve them in d = 10, where the queues outgrow a
    96 GiB GPU and the host's memory.
    """
    import dataclasses

    small = {c.key: c for c in (dataclasses.replace(c, n0=SMOKE["n0"], k0=SMOKE["k0"], m=SMOKE["m"],
                                                     ranks=min(c.ranks, 2), rounds=min(c.rounds, 2))
                                for c in all_cases)}  # fmt: skip
    loosest: dict[tuple, list[float]] = {}
    for c in small.values():
        loosest.setdefault(c.series, []).append(tolerance(c))
    keep = {s: sorted(set(t), reverse=True)[: SMOKE["tolerances_per_series"]] for s, t in loosest.items()}
    return [c for c in small.values() if tolerance(c) in keep[c.series]]


def case_args(case: Case, machine: dict) -> list[str]:
    """The exact search's dimension limit of the machine, and the smaller test set of a smoke run."""
    args = []
    if machine["exact_max_dim"] is not None:
        args += ["--exact-max-dim", str(machine["exact_max_dim"])]
    if machine.get("smoke"):
        args += ["--n-test", str(SMOKE["n_test"])]
    return args


# Every distributed case, the single-rank one too, gets one thread per rank, so its times measure
# what ranks and work stealing buy and not the thread pools.
STUDY = runner.Study(
    description=__doc__, case_module="studies.manuscript.case", results="studies/manuscript/output", cases=cases,
    cost_order=cost_order, smoke=smoke_cases, case_args=case_args, cpu_one_thread=lambda case: "distributed" in case.experiments,
)  # fmt: skip


def load_machine(path: Path) -> dict:
    return runner.load_machine(path, STUDY.results)


def select(all_cases: list[Case], a) -> list[Case]:
    return runner.select(all_cases, a, cost_order)


def command(case: Case, machine: dict, out: Path) -> tuple[list[str], dict]:
    return runner.command(STUDY, case, machine, out)


def execute(case: Case, machine: dict, results: Path, launch=subprocess.Popen) -> dict:
    return runner.execute(STUDY, case, machine, results, launch)


def main(argv: list[str] | None = None) -> None:
    runner.main(STUDY, argv)


if __name__ == "__main__":
    main()
