"""
Tables declared as data and built from a study's cases.csv rows.

A table spec selects the finished cases (``where``), groups them by its row keys (``by``) and gives
each column a source: a column of cases.csv, aggregated over the seeds of a group, optionally from
other cases that share the row keys (the column's extra filters). Every column is written as its
median over seeds with its minimum, maximum and the seed count beside it.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path


def number(v):
    """A cases.csv value as a number, or None (empty, text, NaN)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def matches(row: dict, where: dict) -> bool:
    for k, want in where.items():
        if k == "experiment":
            if want not in str(row.get("experiments", "")).split():
                return False
        elif isinstance(want, bool):
            if str(row.get(k)).lower() not in (str(want).lower(), "1" if want else "0"):
                return False
        elif isinstance(want, (int, float)):
            if number(row.get(k)) != float(want):
                return False
        elif str(row.get(k)) != str(want):
            return False
    return True


def aggregate(values: list[float]) -> dict:
    if not values:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def build_table(cases: list[dict], spec: dict) -> list[dict]:
    """One row per group of ``spec['by']``: every column's median, min, max and seed count over finished cases."""
    done = [r for r in cases if r.get("status") == "done"]
    groups: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for header, source, extra in spec["columns"]:
        where = {**spec["where"], **extra}
        for r in done:
            if matches(r, where):
                key = tuple(r.get(k) for k in spec["by"])
                v = number(r.get(source))
                if v is not None:
                    groups[key][header].append(v)
    out = []
    for key in sorted(groups, key=lambda k: tuple(number(x) if number(x) is not None else str(x) for x in k)):
        row = dict(zip(spec["by"], key, strict=True))
        for header, _source, _extra in spec["columns"]:
            agg = aggregate(groups[key].get(header, []))
            row[header], row[f"{header}.min"], row[f"{header}.max"], row[f"{header}.seeds"] = agg.values()
        out.append(row)
    return out


def write_csv(path: Path, data: list[dict], empty: list[str] | None = None) -> None:
    """``data`` as CSV with the union of its keys as header (``empty`` when there are no rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in data for k in row)) or (empty or [])
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(data)
