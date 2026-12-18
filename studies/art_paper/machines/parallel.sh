#!/bin/bash
# Run the ART paper's study as several shards at once, each a runner over every TOTAL-th case of the cost order,
# all writing to the same results folder; then collect the tables. Each case uses spec.RANKS cores, so N shards
# need N * RANKS cores. To spread the study over several nodes, give each node its own FIRST (shards FIRST to
# FIRST + N - 1 of TOTAL). Run from the repository root; running it again continues where it stopped, since
# finished cases are not run again.
#
#   bash studies/art_paper/machines/parallel.sh N MACHINE [run options, e.g. --experiments convergence]
#   TOTAL=16 FIRST=8 bash studies/art_paper/machines/parallel.sh 8 MACHINE      # the second of two nodes
set -euo pipefail
N=${1:?shards}; MACHINE=${2:?machine profile}; shift 2
TOTAL=${TOTAL:-$N}; FIRST=${FIRST:-0}
PY=${PY:-.venv/bin/python}
for ((i = FIRST; i < FIRST + N; i++)); do
    "$PY" -m studies.art_paper.run run --machine "$MACHINE" --shard "$i/$TOTAL" "$@" &
done
wait
"$PY" -m studies.art_paper.run status --machine "$MACHINE" | tail -5 || true
"$PY" -m studies.art_paper.collect
