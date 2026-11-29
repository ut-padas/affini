"""
The reference ART (the external ART code, a separate checkout) on one of the study's cases: the
study's function, domain, tolerance rule (|f_hat - f| <= tol * max(1, |f|); Lorenz-96 absolute
against tol * max|f|) and test points, with the reference's own builder and its BFS traversal; with
--gpu, its batched GPU optimizer and GPU sampling (--cpu-sampling keeps sampling on the host). Every
10 s it writes how many nodes it has prepared at each depth and its memory to OUT.json, so a run that
is stopped still shows how its tree grew.

    PYTHONPATH=. python studies/manuscript/art_settings/reference.py REFERENCE_CHECKOUT FUNCTION D TOL DEGREE M ITERS OUT.json [--gpu [--cpu-sampling]]
"""

import argparse
import json
import resource
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

ref, function, d, tol, degree, m, iters, out = sys.argv[1:9]
gpu = "--gpu" in sys.argv[9:]
gpu_sampling = gpu and "--cpu-sampling" not in sys.argv[9:]
if gpu:
    # The reference's GPU sampler includes curand_kernel.h, which ships in the nvidia-curand wheel;
    # CuPy's runtime compiler does not search there, so every RawModule gets that include path.
    import cupy
    import nvidia.curand

    _include = "-I" + str(Path(nvidia.curand.__path__[0]) / "include")
    _RawModule = cupy.RawModule

    class RawModuleWithCurand(_RawModule):
        def __init__(self, *a, options=(), **kw):
            super().__init__(*a, options=tuple(options) + (_include,), **kw)

    cupy.RawModule = RawModuleWithCurand
d, tol, degree, m, iters = int(d), float(tol), int(degree), int(m), int(iters)
sys.path[:0] = [ref, ref + "/examples"]

import tree_benchmark_helpers as helpers  # noqa: E402
from art.builder import RegressionTreeBuilder  # noqa: E402
from art.domain import BoxDomain  # noqa: E402

from studies.manuscript import case as study_case  # noqa: E402
from studies.manuscript import spec  # noqa: E402

f_study, _ = study_case.functions(function)
lo, hi = spec.FUNCTIONS[function].domain


def target(X):
    return np.asarray(f_study(np.asarray(X, dtype=float).reshape(-1, d))).reshape(-1)


# Lorenz-96 is tested on its absolute error only, against tol * max|f| (the study takes the maximum
# over its training sample; the test points' maximum stands in for it here)
SCALE = (float(np.max(np.abs(target(np.asarray(study_case.test_points(function, d, (lo, hi), spec.N_TEST))))))
         if function == "lorenz96" else None)


def study_metric(y_true, y_pred):
    """The study's acceptance as one number compared with tol: the worst |error| / max(1, |f|)."""
    y_true, y_pred = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    if not y_true.size:
        return 0.0
    if SCALE is not None:
        return float(np.max(np.abs(y_pred - y_true)) / SCALE)
    return float(np.max(np.abs(y_pred - y_true) / np.maximum(1.0, np.abs(y_true))))


helpers.configured_error_metric = lambda name, relative_error_floor: study_metric

parser = argparse.ArgumentParser()
helpers.add_tree_training_arguments(parser)
args = parser.parse_args([])
args.leaf_degree, args.max_depth, args.error_tolerance = degree, spec.ART_MAX_LEVELS, tol
args.sample_multiplier, args.max_iters, args.seed, args.warmup = m, iters, 0, False
args.traversal = "bfs"
if gpu:
    args.optimizer, args.gpu_sampling = "cupy_batched_cholesky", gpu_sampling

per_depth, start, state = Counter(), time.perf_counter(), {"builder": None, "status": "running"}
_prepare = RegressionTreeBuilder._prepare_node


def counted_prepare(self, job):
    state["builder"] = self
    per_depth[int(job.depth)] += 1
    return _prepare(self, job)


RegressionTreeBuilder._prepare_node = counted_prepare


def snapshot():
    b = state["builder"]
    return {"case": [function, d, tol, degree, m, iters, gpu, gpu_sampling], "status": state["status"],
            "elapsed_s": time.perf_counter() - start, "nodes_prepared_by_depth": dict(sorted(per_depth.items())),
            "deepest": max(per_depth) if per_depth else None, "oracle_queries": getattr(b, "oracle_queries", None),
            "rss_gib": psutil.Process().memory_info().rss / 2**30,
            "rss_peak_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, **state.get("result", {})}


def write():
    with open(out + ".tmp", "w") as fh:
        json.dump(snapshot(), fh, indent=1)
    import os

    os.replace(out + ".tmp", out)


def logger():
    while state["status"] == "running":
        write()
        s = snapshot()
        print(f"[{s['elapsed_s']:6.0f} s] depth {s['deepest']} prepared {sum(per_depth.values()):,} "
              f"rss {s['rss_gib']:.1f} GiB queries {s['oracle_queries']}", flush=True)
        time.sleep(10)


threading.Thread(target=logger, daemon=True).start()
domain = BoxDomain(np.array([[lo, hi]] * d, dtype=float))
try:
    run = helpers.build_tree_benchmark(args, domain, target)
    leaves, stack = 0, [getattr(run.tree, "root", run.tree)]
    while stack:
        n = stack.pop()
        kids = [getattr(n, "left", None), getattr(n, "right", None)]
        if kids[0] is None and kids[1] is None:
            leaves += 1
        stack += [k for k in kids if k is not None]
    X_test = np.asarray(study_case.test_points(function, d, (lo, hi), spec.N_TEST))
    y = target(X_test)
    pred = np.asarray(run.tree.predict(X_test)).reshape(-1)
    state["result"] = {"build_s": run.build_seconds, "leaves": leaves,
                       "e": float(np.linalg.norm(pred - y) / np.linalg.norm(y))}
    state["status"] = "done"
except BaseException as err:  # a MemoryError, CuPy's OutOfMemoryError, or the time cap's SIGTERM
    state["result"] = {"failure": f"{type(err).__name__}: {str(err)[:300]}"}
    state["status"] = "failed"
write()
s = snapshot()
print(f"REF {function} d={d} tol={tol} degree={degree} m={m}: {s['status']} {s.get('failure', '')} elapsed {s['elapsed_s']:.0f} s "
      f"leaves {s.get('leaves')} e {s.get('e')} queries {s['oracle_queries']} rss_peak {s['rss_peak_gib']:.1f} GiB "
      f"depth {s['deepest']} by depth {s['nodes_prepared_by_depth']}", flush=True)
