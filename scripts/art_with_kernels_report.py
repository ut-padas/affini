"""
Tables and figures of ``scripts/art_with_kernels_convergence.py`` results: ART with and without
KRR-enriched leaves, per function, dimension and tolerance.

    python scripts/art_with_kernels_report.py scratch/art_with_kernels/gpu
    python scripts/art_with_kernels_report.py results/ --out report_dir --no-figures

Reads every ``<case>.json`` in the folder and lists every ``<case>.failed.json``. Writes
``REPORT.md`` (to ``--out``, by default the folder itself): the settings, how each function turns a
tolerance into ``(atol, rtol)``, and per function and dimension one table of accuracy and one of cost
and Nystrom centres. The figures (matplotlib, skipped with ``--no-figures`` or when it is missing)
go to ``figures/`` beside the report: relative L2 error against tolerance, training and inference
time against tolerance, and one histogram of centres per leaf for every case of a function.
"""

# The annotations below also run on Pythons older than 3.10, so the tables build on any machine.
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

FUNCTION_ORDER = ("rosenbrock", "spherical_piecewise", "lorenz96", "gaussian")
VARIANTS = ("without_kernels", "with_kernels")
LABELS = {"without_kernels": "quadratic leaves", "with_kernels": "KRR-enriched leaves (krr-poly)"}
# The reference categorical palette's first two slots, in a fixed order per variant; text, grid and
# axis inks from the same palette.
COLORS = {"without_kernels": "#257de0", "with_kernels": "#f47230"}
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(root: Path) -> tuple[dict, list[dict]]:
    """``{function: {dim: {tol: record}}}`` in the study's order, and the failure records."""
    cases: dict = {}
    for path in sorted(root.glob("*.json")):
        if path.name.endswith(".failed.json"):
            continue
        record = json.loads(path.read_text())
        if "with_kernels" in record:
            cases.setdefault(record["function"], {}).setdefault(record["dim"], {})[record["tol"]] = record
    order = {f: i for i, f in enumerate(FUNCTION_ORDER)}
    cases = {
        f: {d: dict(sorted(by_tol.items(), reverse=True)) for d, by_tol in sorted(cases[f].items())}
        for f in sorted(cases, key=lambda f: (order.get(f, len(order)), f))
    }
    failures = [json.loads(p.read_text()) for p in sorted(root.glob("*.failed.json"))]
    return cases, failures


def records(cases: dict) -> list[dict]:
    return [r for by_dim in cases.values() for by_tol in by_dim.values() for r in by_tol.values()]


def fmt(value, kind: str = "num") -> str:
    """One cell: "–" for a missing or non-finite value."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    if kind == "int":
        return f"{int(value):,}"
    if kind == "sci":
        return f"{value:.2e}"
    if kind == "x":
        return f"{value:,.1f}×"
    if kind == "pct":
        return f"{value:.0f}%"
    if kind == "g":
        return f"{value:.3g}"
    if kind == "bool":
        return "yes" if value else "**no**"
    return f"{value:,.2f}"


def ratio(a, b):
    """``a / b``, or None when either is missing or ``b`` is zero."""
    return a / b if a is not None and b else None


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table, the first column left-aligned and the others right-aligned."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join([":--"] + ["--:"] * (len(header) - 1)) + "|"]
    cells = [[cell.replace("|", "\\|") for cell in row] for row in rows]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in cells])


def accuracy_table(by_tol: dict) -> str:
    """Tree size and errors per tolerance; the gain is the base error over the KRR error."""
    rows = []
    for tol, r in by_tol.items():
        b, k = r["without_kernels"], r["with_kernels"]
        rows.append([
            f"{tol:g}", fmt(r["atol"], "sci"), fmt(r["rtol"], "sci"),
            fmt(b["leaves"], "int"), fmt(b["fallback_leaves"], "int"), fmt(b["oracle_evals"], "int"),
            fmt(b["relative_l2"], "sci"), fmt(k["relative_l2"], "sci"),
            fmt(ratio(b["relative_l2"], k["relative_l2"]), "x"),
            fmt(b["q95_pointwise"], "sci"), fmt(k["q95_pointwise"], "sci"),
            fmt(b["q95_tolerance_units"], "g"), fmt(k["q95_tolerance_units"], "g"),
        ])  # fmt: skip
    return table(
        ["tol", "atol", "rtol", "leaves", "fallback", "evaluations", "L2 quad", "L2 KRR", "L2 gain",
         "q95 quad", "q95 KRR", "q95/tol quad", "q95/tol KRR"], rows,
    )  # fmt: skip


def cost_table(by_tol: dict) -> str:
    """Training and inference times per tolerance, and the distribution of centres per leaf."""
    rows = []
    for tol, r in by_tol.items():
        b, k, n = r["without_kernels"], r["with_kernels"], r["nystrom"]
        p = n["centers_per_leaf"]
        rows.append([
            f"{tol:g}", fmt(b["train_seconds"]), fmt(k["train_seconds"]),
            fmt(b["inference_us_per_query"], "num"), fmt(k["inference_us_per_query"], "num"),
            fmt(statistics.fmean(p) if p else None, "num"), fmt(statistics.median(p) if p else None, "num"),
            fmt(min(p) if p else None, "int"), fmt(max(p) if p else None, "int"), fmt(n["cap"], "int"),
            fmt(100.0 * sum(c >= n["cap"] for c in p) / len(p) if p else None, "pct"),
            fmt(n["leaves_on_base_model"], "int"), fmt(n["leaves_worse_at_own_points"], "int"),
            fmt(r["same_tree"], "bool"),
        ])  # fmt: skip
    return table(
        ["tol", "train quad (s)", "train KRR (s)", "infer quad (µs/q)", "infer KRR (µs/q)", "centres mean",
         "median", "min", "max", "cap", "at cap", "on base", "worse", "same tree"], rows,
    )  # fmt: skip


def settings_section(cases: dict) -> str:
    """The settings shared by every case, and each function's tolerance rule."""
    all_records = records(cases)
    first = all_records[0]
    shared = {key: sorted({str(r[key]) for r in all_records}) for key in
              ("device", "backend", "n_test", "max_levels", "repeats", "seed")}  # fmt: skip
    tols = sorted({r["tol"] for r in all_records}, reverse=True)
    lines = [
        "## Settings",
        "",
        "- " + ", ".join(f"{key} {'/'.join(values)}" for key, values in shared.items()),
        f"- tolerances: {', '.join(f'{t:g}' for t in tols)}",
        f"- without kernels: `{first['base'][0]}` {json.dumps(first['base'][1])}",
        f"- with kernels: `{first['krr'][0]}` {json.dumps(first['krr'][1])}; the same tree is built "
        "for both (column \"same tree\")",
        "- ART: one box root, `ceil(50 (d + 1))` starting points; nodes still above tolerance at the "
        "level limit are kept as leaves (column \"fallback\")",
        "",
        "How a tolerance `tol` becomes the ART test `(atol, rtol)` for each function (the tables give "
        "the values used):",
        "",
    ]
    rows = [[f, ", ".join(str(d) for d in by_dim), next(iter(next(iter(by_dim.values())).values()))["tolerance_rule"]]
            for f, by_dim in cases.items()]  # fmt: skip
    lines.append(table(["function", "dimensions", "tolerance rule"], rows))
    return "\n".join(lines)


def legend_section() -> str:
    """What the columns mean."""
    return "\n".join([
        "Columns: *quad* is ART with quadratic least-squares leaves, *KRR* the same tree with "
        "KRR-enriched leaves. L2 is the relative L2 error over the test points, L2 gain the quad error "
        "over the KRR error. q95 is the 95th percentile of the pointwise relative error, and q95/tol "
        "the 95th percentile of the pointwise error in units of the ART tolerance test (≤ 1 passes). "
        "Inference is the median over the timed calls, per query. *Centres* counts the Nystrom centres "
        "the pivoted Cholesky chose per leaf; *at cap* is the share of leaves that reached the cap, "
        "*on base* the leaves that kept the base model, *worse* the leaves whose KRR fit is worse "
        "than the base at their own points.",
    ])  # fmt: skip


def report(cases: dict, failures: list[dict], figures: list[str]) -> str:
    parts = ["# ART with KRR-enriched leaves: convergence over tolerance", "", settings_section(cases), "",
             legend_section()]  # fmt: skip
    if figures:
        parts += ["", "## Figures", ""] + [f"![{Path(f).stem}]({f})" for f in figures]
    for function, by_dim in cases.items():
        for dim, by_tol in by_dim.items():
            rule = next(iter(by_tol.values()))["tolerance_rule"]
            parts += ["", f"## {function}, d = {dim}", "", f"Tolerance rule: {rule}.", "",
                      "Accuracy", "", accuracy_table(by_tol), "", "Cost and Nystrom centres", "",
                      cost_table(by_tol)]  # fmt: skip
    if failures:
        parts += ["", "## Failed cases", ""]
        for failure in failures:
            last = failure.get("error", "").strip().splitlines()[-1:] or ["no traceback"]
            parts.append(f"- {failure.get('case', '?')}: `{last[0]}` (full traceback in `{failure.get('case')}.failed.json`)")
    return "\n".join(parts) + "\n"


def style(ax, xlabel: str, ylabel: str) -> None:
    """Recessive grid and axes, text in the text inks, tolerance decreasing to the right."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(which="both", colors=MUTED, labelsize=8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    low, high = ax.get_ylim()
    # A range under about one and a half decades has at most one labelled power of ten: label the
    # minor ticks too, only 2x and 5x a power of ten when the range is wide enough to crowd them.
    sparse = high > 3 * low
    keep = {2, 5} if sparse else set(range(2, 10))

    def minor_label(v, _):
        return f"{v:.3g}" if round(v / 10 ** math.floor(math.log10(v) + 1e-9)) in keep else ""

    ax.yaxis.set_minor_formatter(FuncFormatter(minor_label) if high < 30 * low else NullFormatter())
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def panels(cases: dict):
    """``(function, dim, by_tol)`` for every function and dimension, the small multiples' order."""
    return [(f, d, by_tol) for f, by_dim in cases.items() for d, by_tol in by_dim.items()]


def series_figure(plt, cases: dict, path: Path, quantity, ylabel: str, title: str, tol_line: bool) -> None:
    """One panel per function and dimension: ``quantity(record, variant)`` against tolerance."""
    cells = panels(cases)
    cols = min(4, len(cells))
    rows = math.ceil(len(cells) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.9 * rows + 0.6), squeeze=False,
                             layout="constrained")  # fmt: skip
    for ax, (function, dim, by_tol) in zip(axes.flat, cells, strict=False):
        tols = list(by_tol)
        if tol_line:
            ax.plot(tols, tols, color=AXIS, linewidth=1.0, linestyle="--", label="error = tol")
        for variant in VARIANTS:
            values = [quantity(r, variant) for r in by_tol.values()]
            ax.plot(tols, values, color=COLORS[variant], linewidth=1.5, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.0, label=LABELS[variant])  # fmt: skip
        style(ax, "tolerance", ylabel)
        ax.set_title(f"{function}, d = {dim}", color=TEXT, fontsize=10)
    for ax in list(axes.flat)[len(cells):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=9,
               labelcolor=TEXT)  # fmt: skip
    fig.suptitle(title, color=TEXT, fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def centres_figure(plt, function: str, by_dim: dict, path: Path) -> None:
    """Histograms of centres per leaf, one row per dimension and one column per tolerance, cap dashed."""
    tols = sorted({t for by_tol in by_dim.values() for t in by_tol}, reverse=True)
    fig, axes = plt.subplots(len(by_dim), len(tols), figsize=(2.4 * len(tols), 2.3 * len(by_dim) + 0.4),
                             squeeze=False, layout="constrained")  # fmt: skip
    for row, (dim, by_tol) in zip(axes, by_dim.items(), strict=True):
        for ax, tol in zip(row, tols, strict=True):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=MUTED, labelsize=7)
            ax.set_title(f"d = {dim}, tol = {tol:g}", color=TEXT, fontsize=8)
            if tol not in by_tol:
                ax.text(0.5, 0.5, "no result", ha="center", va="center", color=MUTED, fontsize=8,
                        transform=ax.transAxes)  # fmt: skip
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            n = by_tol[tol]["nystrom"]
            p, cap = n["centers_per_leaf"], n["cap"]
            # Bins of one width from 0 to past the cap, so every panel of a dimension shares them and
            # leaves at the cap form a bar of their own instead of hiding under the cap line.
            width = max(1, math.ceil(cap / 30))
            edges = [-0.5 + width * i for i in range(math.ceil((cap + 1) / width) + 1)]
            ax.hist(p, bins=edges, color=COLORS["with_kernels"], edgecolor="white", linewidth=0.5, zorder=2)
            ax.axvline(cap, color=MUTED, linestyle="--", linewidth=1.0, zorder=1)
            ax.text(cap, 1.0, " cap", color=MUTED, fontsize=7, va="top", ha="left",
                    transform=ax.get_xaxis_transform())  # fmt: skip
            ax.set_xlim(-0.5, edges[-1] + width)
            ax.grid(True, axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.text(0.03, 0.97, f"{len(p):,} leaves", color=MUTED, fontsize=7, va="top", transform=ax.transAxes)
        row[0].set_ylabel("leaves", color=MUTED, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Nystrom centres per leaf", color=MUTED, fontsize=8)
    fig.suptitle(f"{function}: Nystrom centres per leaf", color=TEXT, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_figures(cases: dict, out: Path) -> list[str]:
    """Write the figures to ``out/figures`` and return their paths relative to ``out``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    specs = [
        ("convergence.png", lambda r, v: r[v]["relative_l2"], "relative L2 error",
         "Relative L2 error against ART tolerance", True),
        ("q95.png", lambda r, v: r[v]["q95_pointwise"], "q95 pointwise relative error",
         "95th percentile of the pointwise relative error", True),
        ("training_time.png", lambda r, v: r[v]["train_seconds"], "training time (s)",
         "Training time (each variant trains the same tree)", False),
        ("inference_time.png", lambda r, v: r[v]["inference_us_per_query"], "inference (µs per query)",
         "Inference time per query", False),
    ]  # fmt: skip
    for name, quantity, ylabel, title, tol_line in specs:
        series_figure(plt, cases, folder / name, quantity, ylabel, title, tol_line)
        written.append(f"figures/{name}")
    for function, by_dim in cases.items():
        name = f"centres_{function}.png"
        centres_figure(plt, function, by_dim, folder / name)
        written.append(f"figures/{name}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder of the study's per-case JSONs")
    parser.add_argument("--out", type=Path, default=None, help="folder for REPORT.md and figures/ (default: root)")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    out = args.out or args.root
    cases, failures = load(args.root)
    if not cases:
        raise SystemExit(f"no results in {args.root}")
    figures: list[str] = []
    if not args.no_figures:
        try:
            figures = make_figures(cases, out)
        except ImportError:
            print("matplotlib is missing: tables only")
    out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text(report(cases, failures, figures))
    print(f"{len(records(cases))} cases, {len(failures)} failed -> {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
