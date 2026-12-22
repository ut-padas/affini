"""
2-D ART leaf partitions on the study's functions, the plain soft search (``art_quadratic``) beside the whitened
search with the moment directions (``art_quadratic_both``): one column per function, the true function on top and
each method's leaves below, with its leaf and query counts.

    python -m studies.art_paper.partitions sweep [function ...]   # leaves and queries per tolerance
    python -m studies.art_paper.partitions plot [--out PNG] [function=tol ...]

Every tree uses the study's settings (spec.ART, spec.ERROR_METRIC, spec.MAX_LEVELS, seed 0) on one CPU process;
the trees are small, so a figure takes seconds. Leaves are coloured greedily so that neighbours never share a colour.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studies.art_paper import case, spec  # noqa: E402

METHODS = {"art_quadratic": "ART", "art_quadratic_both": "ART, whitened + moments"}
OUT = ROOT / "studies" / "art_paper" / "output" / "figures" / "partitions_2d.png"
# The tolerance of each column: trees of tens of leaves, where the partitions are still readable.
TOLERANCES = {"gaussian_mixture": 0.002, "wave": 0.001, "rosenbrock": 0.05, "spherical": 0.1, "kink": 0.005, "crease": 0.002,
              "near_ridge": 0.001, "gaussian_ridge": 0.002, "curved_ridge": 0.003}  # fmt: skip
SWEEP = {"gaussian_mixture": (0.01, 0.005, 0.002), "wave": (0.003, 0.001), "rosenbrock": (0.2, 0.1, 0.05),
         "spherical": (0.2, 0.1), "kink": (0.02, 0.01, 0.005), "crease": (0.01, 0.005, 0.002),
         "near_ridge": (0.003, 0.001), "gaussian_ridge": (0.01, 0.005, 0.002), "curved_ridge": (0.003, 0.001)}  # fmt: skip
# The spherical function jumps across its sphere, so a node cut by the sphere never passes the pointwise test and
# only the depth limit ends it; at spec.MAX_LEVELS the nodes along the sphere halve 50 times.
MAX_LEVELS = {"spherical": 12}
PALETTE = ["#1f77b4", "#8c564b", "#98df8a", "#c7c7c7", "#9edae5", "#d62728", "#f7b6d2", "#ffbb78", "#c5b0d5", "#dbdb8d"]


def functions():
    """
    (title, f, domain) per column; the kink and the crease are case.crease at eps = 0 and spec.CREASE_WIDTH. In 2-D
    the Gaussian ridge has min(4, d) = 2 active coordinates, so it is a plain Gaussian bump.
    """
    from src.problems.spherical_piecewise import DOMAIN, spherical_piecewise

    shift = spec.SHIFTED_MINIMUM - spec.FUNCTIONS["crease"].minimum
    return {
        "gaussian_mixture": ("Gaussian mixture", case.functions("gaussian_mixture"), spec.FUNCTIONS["gaussian_mixture"].domain),
        "wave": ("Plane wave", case.functions("wave"), spec.FUNCTIONS["wave"].domain),
        "rosenbrock": ("Rosenbrock", case.functions("rosenbrock"), spec.FUNCTIONS["rosenbrock"].domain),
        "spherical": ("Spherical piecewise", spherical_piecewise, DOMAIN),
        "kink": (r"Kink ($\varepsilon = 0$)", lambda X: case.crease(X, 0.0) + shift, spec.FUNCTIONS["crease"].domain),
        "crease": (rf"Crease ($\varepsilon = {spec.CREASE_WIDTH:g}$)", case.functions("crease"), spec.FUNCTIONS["crease"].domain),
        "near_ridge": (rf"Near-ridge ($\delta = {spec.NEAR_RIDGE_DELTA:g}$)", case.functions("near_ridge"), spec.FUNCTIONS["near_ridge"].domain),
        "gaussian_ridge": ("Gaussian ridge ($k = 2$ in 2-D)", case.functions("gaussian_ridge"), spec.FUNCTIONS["gaussian_ridge"].domain),
        "curved_ridge": (rf"Curved ridge ($c = {spec.CURVED_RIDGE_C:g}$)", case.functions("curved_ridge"), spec.FUNCTIONS["curved_ridge"].domain),
    }


def train(name: str, tol: float, method: str):
    """One 2-D tree of ``method`` on ``name`` and its training time."""
    from src.config import ARTSettings, TrainingConfig
    from src.core.evaluation import Evaluator
    from src.surrogate import AdaptiveSurrogate

    _, f, (lo, hi) = functions()[name]
    local_model, overrides = spec.METHODS[method]
    config = TrainingConfig(algorithm="art", rtol=tol, error_metric=spec.ERROR_METRIC, local_model=local_model,
                            domain=((lo,) * 2, (hi,) * 2), max_levels=MAX_LEVELS.get(name, spec.MAX_LEVELS), seed=0,
                            art=ARTSettings(**(spec.ART | overrides)))  # fmt: skip
    surrogate = AdaptiveSurrogate()
    t = time.perf_counter()
    surrogate.train(np.empty((0, 2)), config, Evaluator(f_fn=f))
    return surrogate, time.perf_counter() - t


def leaf_colours(ids: np.ndarray) -> np.ndarray:
    """A palette index per grid cell, from a greedy colouring of the leaves that touch on the grid."""
    adjacent: dict[int, set[int]] = {}
    for a, b in ((ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])):
        differ = a != b
        for u, v in set(zip(a[differ].tolist(), b[differ].tolist(), strict=True)):
            adjacent.setdefault(u, set()).add(v)
            adjacent.setdefault(v, set()).add(u)
    colour = np.zeros(int(ids.max()) + 1, dtype=int)
    done: set[int] = set()
    for u in sorted(adjacent, key=lambda k: (-len(adjacent[k]), k)):
        used = {colour[v] for v in adjacent[u] if v in done}
        colour[u] = next(c for c in range(len(adjacent) + 1) if c not in used)
        done.add(u)
    return colour[ids] % len(PALETTE)


def sweep(names: list[str]) -> None:
    for name, tols in SWEEP.items():
        if names and name not in names:
            continue
        for tol in tols:
            row = []
            for method in METHODS:
                s, t = train(name, tol, method)
                row.append(f"{method}: {s.N_src:5,} leaves {s.profiling_stats.get('total_f_evals'):8,} queries {t:5.1f} s")
            print(f"{name:17s} tol {tol:<6g} " + " | ".join(row), flush=True)


def plot(out: Path, picks: dict[str, float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, LogNorm
    from matplotlib.ticker import MaxNLocator

    from src import to_host, xp

    fns, res = functions(), 500
    fig, axes = plt.subplots(1 + len(METHODS), len(picks), figsize=(2.5 * len(picks), 7.8), constrained_layout=True,
                             squeeze=False)  # fmt: skip
    for j, (name, tol) in enumerate(picks.items()):
        title, f, (lo, hi) = fns[name]
        g = np.linspace(lo, hi, res)
        XX, YY = np.meshgrid(g, g)
        P = np.column_stack([XX.ravel(), YY.ravel()])
        F = np.asarray(to_host(f(xp.asarray(P)))).reshape(XX.shape)
        # Rosenbrock spans five decades, so its levels are spaced in log f
        if name == "rosenbrock":
            norm, levels = LogNorm(), np.geomspace(F.min(), F.max(), 30)
        else:
            norm, levels = None, np.linspace(F.min(), F.max(), 30)
        ax = axes[0, j]
        filled = ax.contourf(XX, YY, F, levels=levels, cmap="viridis", norm=norm)
        ax.contour(XX, YY, F, levels=levels[::2], colors="k", linewidths=0.3, alpha=0.4, norm=norm)
        bar = fig.colorbar(filled, ax=ax, location="top", shrink=0.9, aspect=18)
        if norm is None:
            bar.locator = MaxNLocator(4)
            bar.update_ticks()
        else:
            bar.set_ticks([10.0**k for k in range(int(np.ceil(np.log10(F.min()))), int(np.log10(F.max())) + 1)])
        bar.ax.tick_params(labelsize=6)
        ax.set_title(title, fontsize=9)
        for i, method in enumerate(METHODS, start=1):
            s, t = train(name, tol, method)
            ids = np.asarray(to_host(s.route_leaves(xp.asarray(P)))).reshape(XX.shape)
            edge = np.zeros(ids.shape, dtype=bool)
            edge[:, :-1] |= ids[:, :-1] != ids[:, 1:]
            edge[:-1, :] |= ids[:-1, :] != ids[1:, :]
            ax = axes[i, j]
            ax.imshow(leaf_colours(ids), origin="lower", extent=(lo, hi, lo, hi), cmap=ListedColormap(PALETTE),
                      vmin=0, vmax=len(PALETTE) - 1, interpolation="nearest")  # fmt: skip
            ax.imshow(np.ma.masked_where(~edge, edge), origin="lower", extent=(lo, hi, lo, hi), cmap="gray_r",
                      vmin=0, vmax=1, interpolation="nearest")  # fmt: skip
            q = s.profiling_stats.get("total_f_evals")
            ax.text(0.02, 0.02, f"{s.N_src:,} leaves\n{q:,} queries", transform=ax.transAxes, fontsize=7, va="bottom",
                    bbox={"facecolor": "white", "alpha": 0.85, "lw": 0, "pad": 1.5})  # fmt: skip
            print(f"{name} tol {tol:g} {method}: {s.N_src} leaves, {q} queries, {t:.1f} s", flush=True)
        for i in range(axes.shape[0]):
            axes[i, j].set_aspect("equal")
            axes[i, j].tick_params(labelsize=6)
            axes[i, j].xaxis.set_major_locator(MaxNLocator(5))
            axes[i, j].yaxis.set_major_locator(MaxNLocator(5))
        depth = f", {MAX_LEVELS[name]} levels" if name in MAX_LEVELS else ""
        axes[-1, j].set_xlabel(rf"$\tau = {tol:g}${depth}", fontsize=8)
    for i, label in enumerate(("True function", *METHODS.values())):
        axes[i, 0].set_ylabel(label, fontsize=9, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("sweep", "plot"))
    parser.add_argument("picks", nargs="*", help="function=tol, overriding TOLERANCES (plot); functions to sweep (sweep)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.command == "sweep":
        sweep(args.picks)
    else:
        picks = dict(TOLERANCES) | {k: float(v) for k, v in (p.split("=") for p in args.picks)}
        plot(args.out, picks)


if __name__ == "__main__":
    main()
