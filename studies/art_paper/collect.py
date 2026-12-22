"""
Collect the ART paper's study results into data files and build its tables.

    python -m studies.art_paper.collect [--results studies/art_paper/output] [--data <folder>]

Reads ``<results>/cases/*.json`` (case.py, run.py) and writes to ``<data>`` (default
``<results>/data``):

- ``cases.csv``: one row per case, with its settings, its status (done, failed, skipped) and the
  reason, and every scalar it recorded; the training and test errors are prefixed ``train.`` and
  ``test.``, the split-search counters ``counters.`` and the leaves by terminal reason ``art.``;
- ``levels.csv``: one row per case and level;
- ``provenance.json``: the commits, machines and library versions the results came from;
- ``tables/``: the paper's tables (tables.py), as CSV, LaTeX rows and one JSON.

Everything here reads files only, so it runs on a login node and again whenever the tables change.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studies.art_paper import spec, tables  # noqa: E402
from studies.common.tables import write_csv  # noqa: E402

CASE_FIELDS = ("key", "method", "function", "d", "tol", "seed")
RUN_FIELDS = ("queries", "training_points", "leaves", "num_levels", "converged", "train_s", "oracle_s", "predict_s",
              "us_per_query", "wall_s")  # fmt: skip


def rows(results: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """(cases, levels, provenances) from every result file; a case's experiments are the specification's, so a
    run that a later experiment shares (spec.cases merges it) counts for both."""
    experiments = {c.key: c.experiments for c in spec.cases()}
    cases, levels, provs = [], [], []
    for path in sorted((results / "cases").glob("*.json")):
        r = json.loads(path.read_text())
        c = r["case"]
        row = {k: c.get(k) for k in CASE_FIELDS} | {"experiments": " ".join(experiments.get(c["key"], c.get("experiments", ()))), "status": r["status"]}
        fail = r.get("failure") or {}
        row |= {"stage": r.get("stage"), "failure": fail.get("class"), "reason": r.get("reason") or fail.get("message")}
        row |= {k: r.get(k) for k in RUN_FIELDS}
        mem = r.get("memory") or {}
        row |= {"host_peak_gib": mem.get("host_peak_gib"), "device_peak_gib": mem.get("device_peak_gib")}
        for part in ("train", "test"):
            row |= {f"{part}.{k}": v for k, v in (r.get(part) or {}).items()}
        row |= {f"counters.{k}": v for k, v in (r.get("counters") or {}).items()}
        art = r.get("art") or {}
        row |= {f"art.{k}": v for k, v in (art.get("terminal_reasons") or {}).items()}
        row |= {"art.p_unaccepted": art.get("p_unaccepted")} if art else {}
        prov = r.get("provenance") or {}
        row |= {"commit": (prov.get("commit") or "")[:12], "cpu": prov.get("cpu")}
        cases.append(row)
        levels += [{"key": c["key"], **lv} for lv in r.get("level_stats") or []]
        if prov:
            provs.append(prov)
    return cases, levels, provs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "studies" / "art_paper" / "output")
    parser.add_argument("--data", type=Path, default=None)
    a = parser.parse_args(argv)
    data = a.data or a.results / "data"
    cases, levels, provs = rows(a.results)
    write_csv(data / "cases.csv", cases)
    write_csv(data / "levels.csv", levels)
    seen = {}
    for p in provs:  # one entry per (commit, machine): what produced the data
        k = (p.get("commit"), p.get("cpu"))
        seen.setdefault(k, {key: p.get(key) for key in ("commit", "tracked_changes", "python", "libraries", "machine",
                                                         "cpu", "cores", "ram_gib", "environment")} | {"cases": 0})  # fmt: skip
        seen[k]["cases"] += 1
    (data / "provenance.json").write_text(json.dumps(list(seen.values()), indent=1) + "\n")
    built = tables.build(cases, data / "tables")
    states = {}
    for row in cases:
        states[row["status"]] = states.get(row["status"], 0) + 1
    print(f"{len(cases)} cases ({', '.join(f'{k} {v}' for k, v in sorted(states.items()))}); tables: {', '.join(built)}; in {data}")


if __name__ == "__main__":
    main()
