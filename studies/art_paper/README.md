# The ART paper's study

The experiments of the ART paper (adaptive regression trees), from one specification, on any machine.
[`spec.py`](spec.py) is the specification: a setting is changed there and nowhere else. The runner, the
result files and the table machinery are shared with the AFINNI paper's study (`studies/common/`).

## What it runs

**Experiment 2 (convergence):** ART with quadratic leaves and no kernel on Rosenbrock (b = 100) on
[-2, 3]^d, shifted so its minimum is 1, at d = 2, 3, 5, 10 and relative tolerances 0.5, 0.2, 0.1, two
seeds each (24 cases); and the same on the rotated Gaussian mixture of `src.problems` on [-1, 1]^d at
relative tolerances 0.5, 0.2, 0.1, 0.05 (its trees are small, so it goes one tolerance further). The 5-D cases are the
convergence tables (one row per tolerance); every case is in the dimension tables (one block per
tolerance, one row per d).

**Order of convergence (`order`):** the whitened soft search with the moment directions (`art_quadratic_both`) at
further tolerances on both functions and on seven more: Dixon-Price, Rastrigin (d = 2, 3 only, since its wells multiply
tenfold with each dimension) and the five ridge functions, which vary in only k directions. The tolerances
(`spec.ORDER`) are chosen per function so that each dimension has several trees of more than one leaf. Quadratic leaves
predict a relative L2 error of order N^(-3/m) in the number of leaves N, with m = min(k, d), or m = d for a function of
every variable. These cases run on the machine's device, one process each.

| Setting | Value |
|---|---|
| Stopping test | pointwise: every training point of a node passes \|f - f_hat\| / \|f\| < tol (`error_metric="pointwise"`, `rtol` only) |
| Leaves | `quadratic_lsq` |
| ART | `soft_temperature=0.3` (times the std of the scores), `soft_iters=40`, `sample_multiplier=10`, `min_side_fraction=0.05`, `min_side_points=1`; every other `ARTSettings` field at its default |
| Start | one box root and no initial sample: the root queries its own n = ceil(10 p) points |
| Depth | `max_levels=50` |
| Test set | 10^4 d uniform points per (function, d), from `TEST_SEED`, the same for every tolerance and seed |
| Machine | 16 MPI ranks per case, 32 for Rosenbrock at d = 10 (`spec.RANKS`), one CPU thread each, on the CPU; a case stops after 3,000 s and is recorded as a timeout |

## Reproduce

From the repository root:

```bash
M=studies/art_paper/machines/vista-gg.toml          # or workstation.toml
python -m studies.art_paper.run run --smoke --machine $M   # seconds: two small cases, into output-smoke
python -m studies.art_paper.run plan --machine $M          # every case and its state
bash studies/art_paper/machines/parallel.sh 8 $M           # 8 cases at a time (8 x 16 ranks; fewer for the 32-rank 10-D cases); then collect
python -m studies.art_paper.run status --machine $M        # what is done, failed, skipped, left
python -m studies.art_paper.collect                        # data files and tables
```

On Vista, run `parallel.sh` inside a step of a held Grace-Grace job, with `PY` pointing at the environment's Python;
from a login node the step needs the partition, project and time limit
(`srun --jobid=<hold> -p gg -A <project> -t <limit> --overlap -N1 -n1 -c 128 bash studies/art_paper/machines/parallel.sh 8 $M`),
and each case's ranks start as further steps of the same job. With two held nodes, run 8 of 16 shards on each
(`TOTAL=16 FIRST=0` on one, `TOTAL=16 FIRST=8` on the other). A run that stops leaves its finished cases in place: running the
same command again continues with the rest.

The 2-D partition figure (each function's leaves under the plain and the whitened soft search with the moment directions, with the
kink and the spherical piecewise function beside the study's functions) takes seconds on one CPU process:

```bash
SURROGATE_DEVICE=cpu SURROGATE_MPI=off python -m studies.art_paper.partitions plot   # output/figures/partitions_2d.png
python -m studies.art_paper.partitions sweep [function ...]                        # leaves per tolerance, to choose them
```

## What it writes

Under `studies/art_paper/output/` (git-ignored; the profile's `results`):

| Path | Contents |
|---|---|
| `cases/<case>.json` | one result per case: settings, provenance (commit, machine, library versions, thread settings), status and failure, queries, training points, leaves, levels, construction, oracle and test times, training and test errors (pointwise relative quantiles q50/q90/q95/q99, maximum, relative L2), leaves by terminal reason, split-search counters, per-level statistics |
| `logs/<case>.log` | the case's output |
| `data/cases.csv`, `data/levels.csv` | one row per case, per level |
| `data/provenance.json` | the commits and machines behind the data |
| `figures/partitions_2d.png` | the 2-D partition figure (`partitions.py`) |
| `data/tables/*.csv`, `*.tex`, `tables.json` | the tables: median over seeds with min, max and seed count; the `.tex` files are rows in the draft's Experiment 2 layout (queries, construction time, training q95 and relative L2, test time, test q95 and relative L2) in `\artscientific` |

The training errors are measured at the tree's training points: every point ART's sampler drew (each
once, then inherited by its node's children), so an accepted leaf's points pass the tolerance. The
oracle's other queries, one at each node's centre for the Hessian-informed split direction, count among
the queries. Past two million training points the errors use a systematic sample of them (`sampled_every`).

## Adding an experiment or a method

An experiment is a tag on cases in `spec.cases()`; a table is an entry of `TABLES` in `tables.py`. A new
method is a key of `spec.METHODS` (and its settings) that `case.py` trains. Never edit the specification
to make a case fit: a timeout is a result.
