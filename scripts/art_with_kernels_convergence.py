"""
ART with and without KRR-enriched leaves over a range of tolerances: accuracy, cost and the number of
Nystrom centres per leaf, one case per (function, dimension, tolerance).

Every case trains ART twice from the same points with the same settings: with the quadratic
least-squares leaves alone, and with ``krr_enriched`` leaves on that base (``krr_enriching="krr-poly"``,
Gaussian kernel, the model's defaults otherwise). The KRR fit runs after the tree is built, so both
trainings build the same tree; the base run is needed because krr-poly replaces the leaf polynomial by
the one fitted jointly with the kernel. Each model is scored on ``--n-test`` uniform test points and its
inference timed over them (one untimed warm-up, then ``--repeats`` calls, the device synchronized
around each), through the single-process routing path.

Settings follow ``scripts/bench_inference.py``: ``ceil(50 (d + 1))`` uniform starting points in one
box root, ``--max-levels`` (15) levels, every node still above tolerance at the limit kept as a leaf.
The tolerances are the manuscript's convergence grid plus 1e-3, applied per function as
``TOLERANCE_RULES`` says (Rosenbrock and the Gaussian ``atol = rtol = tol``; spherical_piecewise
``rtol = tol``; Lorenz-96 absolute only, ``atol = tol max|f|`` over the test points).

One JSON per case under ``--out`` (default ``scratch/art_with_kernels/<cpu|gpu>``), written when the
case finishes; a rerun skips finished cases made with the same settings (``--force`` reruns them), so
an interrupted job resumes. A case that raises is saved as ``<case>.failed.json`` and the run goes on.
Cases run cheapest first (low dimension, loose tolerance). ``scripts/art_with_kernels_report.py``
turns the folder into tables and figures.

    SURROGATE_DEVICE=gpu SURROGATE_MPI=off .venv/bin/python scripts/art_with_kernels_convergence.py
    SURROGATE_DEVICE=cpu SURROGATE_MPI=off .venv/bin/python scripts/art_with_kernels_convergence.py \\
        --function rosenbrock --dim 2 --tol 0.1 0.05 --n-test 2000 --max-levels 6 --out /tmp/smoke
"""

import argparse
import json
import math
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_inference import (  # noqa: E402
    PROBLEMS,
    Problem,
    configs,
    predictor,
    scores,
    time_inference,
    tolerances,
)

from src import IS_CUPY_BACKEND, PROJECT_DIR, to_host, xp  # noqa: E402
from src.core.evaluation import Evaluator  # noqa: E402
from src.plotting import pointwise_relative_error  # noqa: E402
from src.problems.anisotropic_gaussian import aniso_gaussian  # noqa: E402
from src.surrogate import AdaptiveSurrogate  # noqa: E402

# The manuscript's convergence tolerances (studies/manuscript/spec.py) and 1e-3, the tolerance of the
# KRR studies on ART.
TOLERANCES = (0.1, 0.05, 0.02, 0.01, 0.005, 0.001)
FUNCTIONS: dict[str, tuple[Problem, tuple[int, ...]]] = {
    "rosenbrock": (PROBLEMS["rosenbrock"], (2, 5)),
    "spherical_piecewise": (PROBLEMS["spherical_piecewise"], (2, 5)),
    "lorenz96": (PROBLEMS["lorenz96"], (5,)),
    # The manuscript's Gaussian (studies/manuscript/case.py): randomly rotated, anisotropic.
    "gaussian": (Problem(aniso_gaussian, (-3.0, 3.0), (2, 5), "relative_and_absolute",
                         "randomly rotated anisotropic Gaussian, scalar output"), (2, 5)),
}  # fmt: skip
# How a tolerance becomes (atol, rtol) per function; bench_inference.tolerances applies it.
TOLERANCE_RULES = {
    "relative_and_absolute": "atol = rtol = tol",
    "relative": "rtol = tol (no absolute test)",
    "absolute_scaled": "atol = tol * max|f| over the test points (no relative test)",
}
BASE = ("quadratic_lsq", {})
KRR = ("krr_enriched", {"base": "quadratic_lsq", "kernel": "gaussian", "krr_enriching": "krr-poly"})


def out_dir(args) -> Path:
    return Path(args.out) if args.out else PROJECT_DIR / "scratch" / "art_with_kernels" / ("gpu" if IS_CUPY_BACKEND else "cpu")


def case_name(function: str, d: int, tol: float) -> str:
    return f"{function}_d{d}_tol{tol:g}"


def device_name() -> str:
    if not IS_CUPY_BACKEND:
        return "cpu"
    import cupy as cp

    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def train_and_score(prob: Problem, d: int, X0, X_test, truth, atol, rtol, local_model, args) -> tuple[dict, AdaptiveSurrogate]:
    """Train one ART model, score it and time its inference."""
    opts = SimpleNamespace(max_levels=args.max_levels, seed=args.seed, local_model=local_model[0],
                           local_model_settings=json.dumps(local_model[1]))  # fmt: skip
    model = AdaptiveSurrogate()
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the max_levels warning: fallback leaves are counted below
        model.train(X0, configs(prob, d, atol, rtol, opts)["art"], Evaluator(f_fn=prob.f))
    train_seconds = time.perf_counter() - t
    seconds, (pred, outside) = time_inference(predictor(model, "art", None), X_test, args.repeats)
    p = np.asarray(to_host(pred))
    # Error in units of the tolerance, max(atol, rtol |f|), worst component: <= 1 passes the training test.
    scale = np.maximum(atol or 0.0, (rtol or 0.0) * np.abs(truth))
    reasons = model.leaf_status_counts()["terminal_reason"]
    entry = {
        "leaves": int(model.N_src),
        "fallback_leaves": int(model.N_src) - int(reasons["accepted"]),
        "oracle_evals": int(model.profiling_stats["total_f_evals"]),
        "levels": int(model.profiling_stats["num_levels"]),
        "train_seconds": train_seconds,
        **scores(truth, pred, outside, atol, rtol),
        "q95_pointwise": float(np.quantile(pointwise_relative_error(truth, p), 0.95)),
        "q95_tolerance_units": float(np.quantile(np.max(np.abs(p - truth) / np.maximum(scale, 1e-300), axis=1), 0.95)),
        "inference_seconds": seconds,
        "inference_median_s": float(np.median(seconds)),
        "inference_us_per_query": 1e6 * float(np.median(seconds)) / X_test.shape[0],
    }
    return entry, model


def run_case(function: str, d: int, tol: float, args) -> dict:
    """Both trainings of one (function, d, tol) case and the KRR leaves' centre counts."""
    prob = FUNCTIONS[function][0]
    X0 = xp.asarray(np.random.default_rng(args.seed).uniform(*prob.domain, (math.ceil(50 * (d + 1)), d)))
    X_test = xp.asarray(np.random.default_rng(args.seed + 1).uniform(*prob.domain, (args.n_test, d)))
    truth = np.asarray(to_host(prob.f(X_test)))
    atol, rtol = tolerances(prob, tol, truth)
    record = {"function": function, "dim": d, "tol": tol, "atol": atol, "rtol": rtol,
              "tolerance_rule": TOLERANCE_RULES[prob.tolerance], "outputs": int(truth.shape[1]),
              "n_initial": int(X0.shape[0]), "n_test": args.n_test, "max_levels": args.max_levels,
              "repeats": args.repeats, "seed": args.seed, "backend": "cupy" if IS_CUPY_BACKEND else "numpy",
              "device": device_name(), "base": list(BASE), "krr": list(KRR)}  # fmt: skip
    record["without_kernels"], _ = train_and_score(prob, d, X0, X_test, truth, atol, rtol, BASE, args)
    record["with_kernels"], model = train_and_score(prob, d, X0, X_test, truth, atol, rtol, KRR, args)
    lp = {k: np.asarray(to_host(v)) for k, v in model.leaf_params.items() if k.startswith("krr_")}
    before, after = lp["krr_max_abs_before"], lp["krr_max_abs_after"]
    record["nystrom"] = {
        "centers_per_leaf": lp["krr_rank"].astype(int).tolist(),
        "cap": int(model.local_model.max_centers(d)),
        "points_per_leaf": int(math.ceil(model.local_model.points_per_feature * model.local_model.base.n_features(d))),
        "lambda_median": float(np.median(lp["krr_lambda"])),
        "leaves_on_base_model": int((~lp["krr_active"]).any(axis=1).sum()),
        "leaves_worse_at_own_points": int(np.any(after > before, axis=1).sum()),
    }
    w, k = record["without_kernels"], record["with_kernels"]
    record["same_tree"] = w["leaves"] == k["leaves"] and w["oracle_evals"] == k["oracle_evals"]
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    p.add_argument("--function", nargs="+", choices=list(FUNCTIONS), default=list(FUNCTIONS))
    p.add_argument("--dim", nargs="+", type=int, help="dimensions to run (default: each function's own)")
    p.add_argument("--tol", nargs="+", type=float, default=list(TOLERANCES))
    p.add_argument("--max-levels", type=int, default=15)
    p.add_argument("--n-test", type=int, default=100_000)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output folder (default scratch/art_with_kernels/<cpu|gpu>)")
    p.add_argument("--force", action="store_true", help="rerun cases that are already saved")
    args = p.parse_args()
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    order = {name: i for i, name in enumerate(FUNCTIONS)}
    cases = sorted(((f, d, t) for f in args.function for d in (args.dim or FUNCTIONS[f][1]) if d in FUNCTIONS[f][1]
                    for t in args.tol), key=lambda c: (c[1], -c[2], order[c[0]]))  # fmt: skip
    print(f"{len(cases)} cases on {device_name()} -> {out}", flush=True)
    # One small untimed case first, so the first timed case does not pay for compiling the Numba
    # loops and loading the CUDA kernels.
    t = time.perf_counter()
    run_case("rosenbrock", 2, 0.1, SimpleNamespace(**{**vars(args), "max_levels": 3, "n_test": 1000, "repeats": 1}))
    print(f"warm-up {time.perf_counter() - t:.1f} s", flush=True)
    for function, d, tol in cases:
        path = out / f"{case_name(function, d, tol)}.json"
        if path.exists() and not args.force:
            saved = json.loads(path.read_text())
            if all(saved.get(s) == (list(v) if isinstance(v, tuple) else v) for s, v in
                   (("n_test", args.n_test), ("max_levels", args.max_levels), ("repeats", args.repeats),
                    ("seed", args.seed), ("backend", "cupy" if IS_CUPY_BACKEND else "numpy"), ("base", BASE), ("krr", KRR))):  # fmt: skip
                print(f"[{path.stem}] saved, skipped", flush=True)
                continue
        t = time.perf_counter()
        try:
            record = run_case(function, d, tol, args)
        except Exception:
            (out / f"{path.stem}.failed.json").write_text(json.dumps({"case": path.stem, "error": traceback.format_exc()}))
            print(f"[{path.stem}] FAILED:\n{traceback.format_exc()}", flush=True)
            continue
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
        (out / f"{path.stem}.failed.json").unlink(missing_ok=True)
        w, k, ny = record["without_kernels"], record["with_kernels"], record["nystrom"]
        ranks = np.array(ny["centers_per_leaf"])
        print(f"[{path.stem}] {k['leaves']:,} leaves, {k['oracle_evals']:,} evals; L2 {w['relative_l2']:.2e} -> "
              f"{k['relative_l2']:.2e}; train {w['train_seconds']:.1f} / {k['train_seconds']:.1f} s; inference "
              f"{w['inference_us_per_query']:.3f} / {k['inference_us_per_query']:.3f} us/query; centres mean "
              f"{ranks.mean():.1f} (cap {ny['cap']}, {100 * np.mean(ranks == ny['cap']):.0f}% at it); "
              f"{time.perf_counter() - t:.0f} s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
