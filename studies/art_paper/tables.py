"""
The ART paper's tables, declared as data (studies.common.tables) and built from collect.py's rows.

Each column is its median over seeds with the minimum, maximum and seed count beside it. The
convergence table is the 5-D cases by tolerance, the dimension table every case by tolerance and d.
Both are also written as LaTeX rows in the draft's Experiment 2 layout (queries, construction time,
training q95 and relative L2, test time, test q95 and relative L2), with numbers in the paper's
``\\artscientific{mantissa}{exponent}`` macro, so no number is typed into the manuscript by hand.
"""

import json
import math
from pathlib import Path

from studies.common.tables import build_table, write_csv

COLUMNS = [("queries", "queries", {}), ("leaves", "leaves", {}), ("levels", "num_levels", {}),
           ("train_s", "train_s", {}), ("oracle_s", "oracle_s", {}),
           ("train_q95", "train.q95", {}), ("train_rel_l2", "train.rel_l2", {}),
           ("test_s", "predict_s", {}), ("test_us_per_query", "us_per_query", {}),
           ("test_q50", "test.q50", {}), ("test_q90", "test.q90", {}), ("test_q95", "test.q95", {}),
           ("test_q99", "test.q99", {}), ("test_max", "test.max", {}), ("test_rel_l2", "test.rel_l2", {}),
           ("p_unaccepted", "art.p_unaccepted", {})]  # fmt: skip
TABLES = {
    "convergence": {"where": {"experiment": "convergence"}, "by": ("function", "method", "d", "tol"), "columns": COLUMNS},
    "dimension": {"where": {"experiment": "dimension"}, "by": ("function", "method", "tol", "d"), "columns": COLUMNS},
}
# The draft's Experiment 2 columns, in its order.
LATEX = ("queries", "train_s", "train_q95", "train_rel_l2", "test_s", "test_q95", "test_rel_l2")


def sci(x) -> str:
    """``x`` in the paper's \\artscientific macro with three significant digits; "--" when missing."""
    if x is None or x != x:
        return "--"
    if x == 0:
        return r"\artscientific{0}{0}"
    e = math.floor(math.log10(abs(x)))
    m = round(x / 10**e, 2)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return rf"\artscientific{{{m:.2f}}}{{{e}}}"


def latex(rows: list[dict], first: str) -> str:
    """One LaTeX row per table row: the row's ``first`` key, then the draft's columns."""
    return "\n".join(f"    {row[first]} & " + " & ".join(sci(row[c]) for c in LATEX) + r" \\" for row in rows) + "\n"


def build(cases: list[dict], folder: Path) -> list[str]:
    """Write every table to ``folder`` as <name>.csv and <name>.tex, and all of them to tables.json; returns their names."""
    folder.mkdir(parents=True, exist_ok=True)
    built = {name: build_table(cases, spec) for name, spec in TABLES.items()}
    for name, data in built.items():
        write_csv(folder / f"{name}.csv", data, empty=["empty"])
    (folder / "convergence.tex").write_text(latex(built["convergence"], "tol"))
    by_tol: dict[str, list] = {}
    for row in built["dimension"]:
        by_tol.setdefault(row["tol"], []).append(row)
    (folder / "dimension.tex").write_text("".join(f"% tol = {tol}\n" + latex(rows, "d") for tol, rows in by_tol.items()))
    (folder / "tables.json").write_text(json.dumps(built, indent=1) + "\n")
    return list(built)
