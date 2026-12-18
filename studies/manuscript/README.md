# The manuscript study

Every experiment of the AFINNI paper, from one specification, on any machine. The experiments of
errors and evaluations (convergence, dimension, absolute tolerance) also run ART, with affine and
with quadratic leaves, on the same samples, tolerances and test points. The settings are the
technical companion's Appendix A (`docs/report/`), and [`spec.py`](spec.py) is the same
specification as code: a change to one is a change to the other.

## Reproduce the paper

From the repository root:

```bash
uv sync --locked                                     # once; add --extra gpu on a CUDA machine
M=studies/manuscript/machines/workstation.toml       # or vista-gh.toml / vista-gg.toml

python -m studies.manuscript.run run --smoke --machine $M --seeds 0   # minutes: checks this machine end to end
python -m studies.manuscript.run plan --machine $M                    # every case, with projected cost
python -m studies.manuscript.run run --machine $M                     # hours to days; resumable
python -m studies.manuscript.run status --machine $M                  # what is done, failed, skipped, left
python -m studies.manuscript.collect                                  # data files and tables
```

(`make study-smoke`, `study-plan`, `study-run`, `study-status` and `study-collect` run the same,
with `MACHINE=<profile>`.)

## On Vista

Once, on a compute node (docs/USAGE.md, "HPC clusters", has the cache settings for `$WORK`):

```bash
idev -p gh -N 1 -n 1 -t 01:00:00
uv sync --locked --extra gpu --extra mpi-system
```

Then, from the repository root, check both node types (minutes), then submit the study:

```bash
sbatch -p gh -N 1 -n 1   -t 00:30:00 studies/manuscript/machines/vista.sbatch gh-smoke
sbatch -p gg -N 1 -n 4   -t 00:30:00 studies/manuscript/machines/vista.sbatch gg-smoke
sbatch -p gh -N 1 -n 1   -t 48:00:00 studies/manuscript/machines/vista.sbatch gh    # every GPU case
sbatch -p gg -N 1 -n 128 -t 48:00:00 studies/manuscript/machines/vista.sbatch gg    # the distributed experiment
```

A job that reaches its time limit leaves its finished cases in place: resubmit the same command
until `status` shows nothing pending. To use several GH200 nodes at once, submit one job per shard
with `SHARD=i/n` (and `EXPERIMENTS` to narrow the experiments; examples at the top of
`machines/vista.sbatch`): the jobs share the results folder and never run the same case. The distributed experiment runs on a Grace-Grace (CPU) node
with one thread per rank, the single-rank case too, so its times compare ranks, not thread pools.
The two jobs write to the same results folder, and `collect` at the end of each builds the tables
from everything finished.

## How it runs

The runner is shared with the ART paper's study (`studies/common/runner.py`); this study supplies its cases, its smoke size and the options a case is launched with (`run.py`).

- **Cases.** A case is one training run and its predictions, named by its settings
  (`rosenbrock_d5_tol0.01_hessian_s3`, or `rosenbrock_d5_tol0.01_art_quadratic_s3` for ART; `--only art_`
  selects the ART cases). Experiments are tags on cases, so a run that serves two
  experiments runs once. `spec.cases()` lists all of them.
- **Order.** Seed 0 of every case first, then the other seeds; within a seed, small d and loose
  tolerances first (`spec.cost_order`).
- **One process per case,** with the machine's device and MPI launcher, an empty stdin and the
  machine's time limit. Finished and failed cases are not run again (`--retry-failed` reruns
  failures), so `run` resumes where it stopped.
- **Projection.** Before a case, `run` projects its time and host memory from the cases already
  measured: another seed of the same case, or the growth between the two next-looser tolerances of
  its series. A case projected over the machine's limit, or whose series already ran out of memory
  or time at a looser tolerance or at another seed of the same tolerance, is recorded as `skipped`
  with the reason (`--force` runs it). A
  later run on a larger machine tries skipped cases again.
- **Failures** end one case: the host memory guard, the GPU running out of memory, the time limit,
  a kill by the system, any error. Each is recorded with its class and the stage it reached, and
  the run continues.

## What it writes

Under `studies/manuscript/output/` (the profile's `results`):

| Path | Contents |
|---|---|
| `cases/<case>.json` | one result per case: settings, provenance (commit, machine, library versions), status and failure, counts, times, memory, the candidate search's and the exact search's metrics, per-level statistics, iterative rounds |
| `logs/<case>.log` | the case's output |
| `data/cases.csv` | one row per case: every scalar of its result (`cand.*` and `exact.*` metrics) |
| `data/levels.csv`, `data/rounds.csv` | per level, per iterative round |
| `data/provenance.json` | the commits, machines and libraries behind the data |
| `data/tables/*.csv`, `tables.json` | the paper's tables: median over seeds, with min, max and seed count; the convergence, dimension and absolute tables have one row per method, and ART's `p_o` and `e_in` cells are empty (routing leaves no test point outside) |

The tables are declared in [`tables.py`](tables.py) (`TABLES`): a column is a `cases.csv` column
aggregated over seeds, so adding, dropping or renaming one is an edit there and a rerun of
`collect`, never of the study.

`make report-study` turns the convergence, dimension and absolute tables into the companion's
Appendix A results (`docs/report/figures/study.json`, read by the appendix), with every row the
study specifies: a row whose cases have not finished says why (not finished yet, out of memory or
time, or skipped by the projection), so the appendix can be rebuilt while the study runs. It also
draws the appendix's three result figures (`docs/report/figures/study-*.svg`): error against
evaluations for every convergence problem, cost against dimension, and AFINNI's candidate search
against its exact search where they disagree. When `studies/manuscript/output/art_settings/` holds
the runs of `art_settings/` (ART at the reference ART's current defaults, and the reference ART on
the cases that ran out of memory; see its README), it also writes the tables of Appendix A's "ART with
fewer points per node" and "Why some runs did not finish".

## Machine profiles

[`machines/`](machines) holds one TOML file per kind of machine: `device` (`gpu`, `cpu`, `auto`),
`mpi_launcher`, `max_ranks`, `case_timeout_h`, and optionally `host_memory_gib` (default 90% of the
machine's RAM, read at run time) and `exact_max_dim` (skip the exact search above this d). Copy one
for a new machine.

## For an agent

Asked to reproduce the paper: run the smoke check, then `plan`, `run` and `collect` as above, with
the profile of the machine at hand. Report `status` (how many cases are done, failed and skipped,
and why) and the tables' folder. Never edit `spec.py` to make a case fit: a skipped case is a result.
