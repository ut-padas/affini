"""Draw the panels of the companion's section on the affine search proxy and write proxy.json.

Usage, from the repository root:

    SURROGATE_DEVICE=cpu SURROGATE_MPI=off PYTHONPATH=. .venv/bin/python docs/report/figures/appendix/proxy.py

The panels score every cut of one two-dimensional node, f = 4 x_2^2 + |x_1|, with the leaf model
(quadratic) and with three cheaper fits: affine in f, affine in the residual of the node's leaf fit,
and the library's proxy (``ARTPlan._search_rows``). All scores are the library's ``hard_sse``. The
script stops unless the closed forms the text states for |t| on [-1, 1] hold on a fine grid.

The tables read recorded trainings, proxy_runs.json: ``--collect FILE ...`` rewrites it from the
JSON-lines records of a benchmark run (a later file replaces an earlier one's record of the same run).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_figures as mf  # noqa: E402
import numpy as np  # noqa: E402
from make_figures import CYAN, DARK, GREY, RED, plt  # noqa: E402

from src.art import ARTPlan, Domain, Roots, SplitRows, hard_sse  # noqa: E402
from src.config import TrainingConfig  # noqa: E402
from studies.art_paper import spec as study  # noqa: E402

RUNS = mf.OUT / "proxy_runs.json"
POINTS, MIN_SIDE = 600, 0.05
DESIGNS = ("f", "residual", "proxy", "full")
# (record's case, tolerance, label) in the order of the tables
DESIGN_CASES = (("bowl3_d6", 0.01, "Wave + strong bowl"), ("masked_d13", 0.003, "Weak wave + strong quadratic"),
                ("wave_d16", 0.003, "Wave"), ("crease_d16", 0.01, "Two creases"),
                ("gaussian_mixture_d16", 0.1, "Gaussian mixture"), ("gaussian_ridge_d16", 0.02, "Gaussian ridge"),
                ("curved_ridge_d16", 0.01, "Curved ridge"))  # fmt: skip
HIGH_D_CASES = (("wave_d32", 0.01, "Wave"), ("near_ridge_d32", 0.01, "Near-ridge"), ("crease_d32", 0.02, "Two creases"),
                ("gaussian_mixture_d32", 0.1, "Gaussian mixture"), ("wave_d50", 0.01, "Wave"),
                ("crease_d50", 0.02, "Two creases"), ("wave_d64", 0.01, "Wave"), ("crease_d64", 0.02, "Two creases"))  # fmt: skip


def plan_2d() -> ARTPlan:
    """ART with quadratic leaves whose search always uses the proxy, at d = 2."""
    cfg = TrainingConfig(atol=1.0, algorithm="art", domain=([-1] * 2, [1] * 2), local_model="quadratic_lsq",
                         art={"affine_search_from": 1, "sample_multiplier": 50, "soft_iters": 200, "soft_temperature": 0.1,
                              "soft_coordinates": "raw", "moment_directions": False})  # fmt: skip
    return ARTPlan(cfg, 2, 1, Domain(-np.ones(2), np.ones(2)), Roots.build("box", 2, 1))


def node(U, y, Phi, ridge=1e-8) -> SplitRows:
    return SplitRows(U, y, Phi, np.zeros(len(U), dtype=np.int64), np.array([len(U)]), ridge=ridge)


def affine(U):
    return np.hstack([U, np.ones((len(U), 1))])


def profile(rows: SplitRows, w, cuts) -> np.ndarray:
    """The two-child SSE of every cut along ``w``, as a fraction of the uncut fit's SSE."""
    w = np.asarray(w, dtype=float)[None]
    fits = rows if rows.center is None else rows.at_plane(w)[0]
    G, B = fits.gram()
    beta = fits.solve(G, B)[0]
    whole = float(np.sum((fits.Y - fits.Phi @ beta) ** 2))
    return np.array([float(hard_sse(fits, w, np.array([z]), 1)[0][0]) for z in cuts]) / whole


def draw(ax_name, cuts, curves, title) -> None:
    fig, ax = plt.subplots(figsize=(2.25, 1.75))
    for y, style in curves:
        ax.plot(cuts, y, **style)
        j = int(np.argmin(y))
        if style.get("zorder", 0) >= 3:
            ax.plot(cuts[j], y[j], "o", ms=3.6, color=style["color"], zorder=5)
    ax.set_ylim(-0.04, 1.12)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(title, fontsize=7, labelpad=1)
    ax.set_ylabel("error left by the cut", fontsize=7, labelpad=1)
    ax.tick_params(labelsize=6.5, length=2, pad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="lower left", handlelength=1.3, borderaxespad=0.1, labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    mf.save(fig, ax_name)


def profiles(plan: ARTPlan) -> dict:
    """The three panels: which cut each cheap fit prefers, beside the leaf model's judgement."""
    U = np.random.default_rng(mf.SEED).uniform(-1, 1, (POINTS, 2))
    y = (4 * U[:, 1] ** 2 + np.abs(U[:, 0]))[:, None]
    leaf = node(U, y, np.asarray(plan.model.features(U)))
    proxy = plan._search_rows(leaf, plan._node_frame(leaf))
    f_rows, r_rows = node(U, y, affine(U)), node(U, proxy.Y, affine(U))
    e1, e2 = (1.0, 0.0), (0.0, 1.0)
    cuts = np.linspace(*np.quantile(U[:, 0], [MIN_SIDE, 1 - MIN_SIDE]), 181)
    leaf1, leaf2 = profile(leaf, e1, cuts), profile(leaf, e2, cuts)
    f1, f2 = profile(f_rows, e1, cuts), profile(f_rows, e2, cuts)
    r1, p1, p2 = profile(r_rows, e1, cuts), profile(proxy, e1, cuts), profile(proxy, e2, cuts)
    truth = {"color": GREY, "lw": 1.0, "ls": "--", "zorder": 2}
    draw("proxy-f", cuts, [(f1, {"color": DARK, "lw": 1.1, "zorder": 3, "label": "across $x_1$"}),
                           (f2, {"color": RED, "lw": 1.1, "zorder": 3, "label": "across $x_2$"})], "cut position")  # fmt: skip
    draw("proxy-residual", cuts, [(leaf1, {**truth, "label": "leaf model"}),
                                  (r1, {"color": RED, "lw": 1.1, "zorder": 3, "label": "affine"})], "cut across $x_1$")  # fmt: skip
    draw("proxy-feature", cuts, [(leaf1, {**truth, "lw": 3.2, "alpha": 0.45, "ls": "-", "label": "leaf model"}),
                                 (p1, {"color": CYAN, "lw": 1.1, "zorder": 3, "label": "proxy"})], "cut across $x_1$")  # fmt: skip
    at0 = int(np.argmin(np.abs(cuts)))
    best = int(np.argmin(r1))
    if not (f2.min() < f1.min() and leaf1.min() < 0.05 < 0.5 < leaf2.min() and p1.min() < 0.05 and abs(cuts[np.argmin(p1)]) < 0.05
            and r1[at0] > r1[best] and abs(cuts[best]) > 0.2 and p2.min() > 0.5):  # fmt: skip
        raise SystemExit("The profiles do not show what the section says about them.")
    pct = lambda v: f"{100 * v:.0f}"  # noqa: E731
    return {"points": POINTS, "f_x1": pct(f1.min()), "f_x2": pct(f2.min()), "leaf_x1": pct(leaf1.min()),
            "leaf_x2": pct(leaf2.min()), "residual_at_0": pct(r1[at0]), "residual_best": pct(r1[best]),
            "residual_cut": f"{abs(cuts[best]):.2f}", "leaf_at_residual_cut": pct(leaf1[best]),
            "proxy_x1": pct(p1.min())}  # fmt: skip


def check_abs_forms() -> None:
    """For |t| on [-1, 1]: the quadratic fit 3/16 + 15/16 t^2, and an affine pair's gain of 1/16 at the cut t = 0."""
    n = 200_000
    t = (np.arange(n) + 0.5) / n * 2 - 1
    r = np.abs(t) - 3 / 16 - 15 / 16 * t**2
    ortho = [np.mean(r), np.mean(r * t), np.mean(r * t**2)]
    h = t > 0
    slope = np.cov(t[h], r[h], bias=True)[0, 1] / np.var(t[h])
    gain = slope**2 * np.var(t[h]) / np.mean(r**2)
    if not (np.allclose(ortho, 0, atol=1e-8) and np.isclose(slope, 1 / 16, rtol=1e-6) and np.isclose(gain, 1 / 16, rtol=1e-6)
            and np.isclose(np.mean(r**2), 1 / 192, rtol=1e-6)):  # fmt: skip
        raise SystemExit("The closed forms for |t| do not hold.")


def scale_panel(plan: ARTPlan) -> dict:
    """The proxy's error of the right cut on shrunken copies of one node, with raw and with scaled features."""
    U = np.random.default_rng(mf.SEED).uniform(-1, 1, (POINTS, 2))
    y = (4 * U[:, 1] ** 2 + np.abs(U[:, 0]))[:, None]
    Phi = np.asarray(plan.model.features(U))
    shrink = np.logspace(0, -4, 33)
    raw, scaled = [], []
    for c in shrink:
        V = 0.5 + c * U
        leaf = node(V, y, Phi)
        rows = plan._search_rows(leaf, plan._node_frame(leaf))
        t = V[:, :1] - V[:, :1].mean()
        scaled.append(profile(rows, (1.0, 0.0), [0.5])[0])
        raw.append(profile(node(V, rows.Y, np.hstack([affine(V), t**2])), (1.0, 0.0), [0.5])[0])
    fig, ax = plt.subplots(figsize=(2.6, 1.75))
    ax.plot(shrink, raw, color=RED, lw=1.1, label="$[u, 1, t^2]$")
    ax.plot(shrink, scaled, color=CYAN, lw=1.1, label="$[v, 1, t^2 / a^T C a]$")
    ax.set_xscale("log")
    ax.set_xlim(1, 1e-4)
    ax.set_ylim(-0.04, 1.12)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("node shrunk by this factor", fontsize=7, labelpad=1)
    ax.set_ylabel("error left by the right cut", fontsize=7, labelpad=1)
    ax.tick_params(labelsize=6.5, length=2, pad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="center right", handlelength=1.3, borderaxespad=0.1)
    fig.tight_layout(pad=0.2)
    mf.save(fig, "proxy-scale")
    if not (max(scaled) < 0.05 and raw[0] < 0.05 and raw[-1] > 0.8):
        raise SystemExit("The scaled proxy depends on the node's width, or the raw one does not.")
    lost = shrink[int(np.argmax(np.array(raw) > 0.5))]
    return {"lost_at": f"{lost:.0e}".replace("e-0", "e-")}


def collect(paths: list[Path]) -> None:
    """Keep what the tables need of each run in proxy_runs.json, one record per (case, tolerance, design, seed)."""
    label = {"before": "f", "after": "residual"}
    wanted = {(c, t) for c, t, _ in (*DESIGN_CASES, *HIGH_D_CASES)}
    kept: dict = {}
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["method"] != "art_quadratic_both" or (r["case"], r["tol"]) not in wanted:
                continue
            design = "full" if r["affine_search_from"] is None else label.get(r["label"], "proxy")
            key = (r["case"], r["tol"], design, r["seed"])
            if r["status"] == "done" or key not in kept:
                done = {k: r[k] for k in ("leaves", "queries", "train_s", "max_tol")} if r["status"] == "done" else {"cap_s": r["cap_s"]}
                kept[key] = {"case": r["case"], "tol": r["tol"], "d": r["d"], "design": design, "seed": r["seed"],
                             "status": r["status"], **done}  # fmt: skip
    rows = [kept[k] for k in sorted(kept, key=lambda k: (k[0], k[1], DESIGNS.index(k[2]), k[3]))]
    RUNS.write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")


def tables() -> dict:
    """Medians over the seeds of each case and design."""
    runs = json.loads(RUNS.read_text())

    def cell(case, tol, design):
        rs = [r for r in runs if (r["case"], r["tol"], r["design"]) == (case, tol, design)]
        done = [r for r in rs if r["status"] == "done"]
        if not rs:
            return None
        if len(done) < len(rs):
            return {"cap": f"{rs[0]['cap_s']}", "seeds": len(rs)}
        med = lambda k: statistics.median(r[k] for r in done)  # noqa: E731
        return {"leaves": f"{med('leaves'):,.0f}", "evals": f"{med('queries'):,.0f}", "time": f"{med('train_s'):.1f}",
                "max": f"{med('max_tol'):.2f}", "seeds": len(done), "leaves_n": med("leaves"), "time_n": med("train_s")}  # fmt: skip

    def rows(cases):
        return [{"name": name, "case": c, "d": int(c.rsplit("_d", 1)[1]), "tol": f"{t:g}", **{g: cell(c, t, g) for g in DESIGNS}}
                for c, t, name in cases]  # fmt: skip

    designs, high = rows(DESIGN_CASES), rows(HIGH_D_CASES)
    both = [r for r in high if r["full"] and "leaves" in r["full"]]
    ratio = [r["proxy"]["leaves_n"] / r["full"]["leaves_n"] for r in both]
    speed = [r["full"]["time_n"] / r["proxy"]["time_n"] for r in both]
    curved = next(r for r in designs if r["case"] == "curved_ridge_d16")
    return {"designs": designs, "high": high, "high_leaf_ratio": f"{max(ratio):.2f}",
            "high_speed": [f"{min(speed):.0f}", f"{max(speed):.0f}"],
            "curved_excess": f"{100 * (curved['proxy']['leaves_n'] / curved['full']['leaves_n'] - 1):.0f}"}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", nargs="+", type=Path, metavar="FILE")
    args = parser.parse_args()
    if mf.IS_CUPY_BACKEND:
        raise SystemExit("Run with SURROGATE_DEVICE=cpu: the panels and their numbers are the CPU results.")
    if args.collect:
        collect(args.collect)
    check_abs_forms()
    plan = plan_2d()
    out = {"profile": profiles(plan), "scale": scale_panel(plan), "settings": {"m": study.ART["sample_multiplier"]}, **tables()}
    (mf.OUT / "proxy.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
