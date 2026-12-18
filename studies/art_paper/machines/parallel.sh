#!/bin/bash
# Run the ART paper's study as N shards at once on one node, each a runner over every N-th case of
# the cost order, all writing to the same results folder; then collect the tables. Run from the
# repository root; resubmitting continues where it stopped, since finished cases are not run again.
#
#   bash studies/art_paper/machines/parallel.sh N MACHINE [run options, e.g. --experiments convergence]
set -euo pipefail
N=${1:?shards}; MACHINE=${2:?machine profile}; shift 2
PY=${PY:-.venv/bin/python}
for ((i = 0; i < N; i++)); do
    "$PY" -m studies.art_paper.run run --machine "$MACHINE" --shard "$i/$N" "$@" &
done
wait
"$PY" -m studies.art_paper.run status --machine "$MACHINE" | tail -5 || true
"$PY" -m studies.art_paper.collect
