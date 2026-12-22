"""
Plan, run and follow the ART paper's study on one machine.

    python -m studies.art_paper.run plan   --machine studies/art_paper/machines/vista-gg.toml
    python -m studies.art_paper.run run    --machine ... [--experiments convergence] [--only REGEX] [--shard i/n]
    python -m studies.art_paper.run status --machine ...

The runner is ``studies/common/runner.py`` (resuming, projected costs and skips, shards, failure
records); this module gives it the study's cases (spec.py). Experiment 2's cases run on the CPU, on
spec.RANKS[function][d] MPI ranks with one thread each, so construction and test times compare across cases;
its device and order cases and Experiment 3's run on one process on the machine's device (the GPU on machines/vista-gh*.toml). Results go to
``<results>/cases/<key>.json`` and logs to ``<results>/logs/``. ``machines/parallel.sh`` runs
several shards at once on one node.
"""

import dataclasses
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studies.art_paper.spec import Case, cases, cost_order  # noqa: E402
from studies.common import runner  # noqa: E402

# --smoke: each function's loosest tolerance at the two smallest dimensions, seed 0, on two ranks and fewer test points.
SMOKE_TEST_POINTS = 2000
SMOKE_RANKS = 2


def smoke_cases(all_cases: list[Case]) -> list[Case]:
    loosest = {f: max(c.tol for c in all_cases if c.function == f) for f in {c.function for c in all_cases}}
    dims = sorted({c.d for c in all_cases})[:2]
    return [dataclasses.replace(c, ranks=SMOKE_RANKS) for c in all_cases
            if c.tol == loosest[c.function] and c.d in dims and c.seed == 0]  # fmt: skip


def case_args(case: Case, machine: dict) -> list[str]:
    return ["--n-test", str(SMOKE_TEST_POINTS)] if machine.get("smoke") else []


STUDY = runner.Study(
    description=__doc__, case_module="studies.art_paper.case", results="studies/art_paper/output", cases=cases,
    cost_order=cost_order, smoke=smoke_cases, case_args=case_args,
    # Experiment 2's cases measure CPU ranks; its device and order cases and Experiment 3's run on one process on the machine's device.
    cpu_one_thread=lambda case: not {"structure", "device", "order"} & set(case.experiments),
)  # fmt: skip


def execute(case: Case, machine: dict, results: Path, launch=subprocess.Popen) -> dict:
    return runner.execute(STUDY, case, machine, results, launch)


def main(argv: list[str] | None = None) -> None:
    runner.main(STUDY, argv)


if __name__ == "__main__":
    main()
