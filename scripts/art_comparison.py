"""
Side-by-side comparison of the reference ART code and this library's ART on the reference's own
benchmark problems.

The target function, its domain and the test set all come from an ART checkout
(``examples/tree_high_dim_benchmark.py`` and ``examples/tree_benchmark_helpers.py``), and
both models are scored by ART's ``evaluate_tree_benchmark`` on the same independent
uniform test points (``10000 * d`` by default, seed ``--test-seed``). This library's ART uses
the reference's settings: affine leaves, the pointwise relative stopping rule with ART's
``--error-tolerance``, ``--max-depth`` levels, ART's ``--sample-multiplier`` and, as its soft
search's iteration cap, ART's ``--max-iters`` (``--library-soft-iters`` overrides it), starting
from ``ceil(multiplier * (d + 1))`` uniform points (ART's exact box root).

Arguments not listed below are passed to ART's benchmark parser unchanged, so ART runs
in whatever configuration they select. Its defaults are the ``hit_and_run`` sampler and the
``cpu`` soft optimizer with DFS traversal; ART's fastest CPU-only configuration adds
``--sampler parallel_numba`` (multithreaded compiled chains; its other optimizers need a
GPU). Compare against that one when timing matters, e.g.::

    SURROGATE_DEVICE=cpu SURROGATE_MPI=off PYTHONPATH=. python scripts/art_comparison.py \\
        --art-path ../Adaptive-Regression-Trees-ART- --benchmark quadratic --dimension 2 \\
        --sampler parallel_numba

ART's fastest GPU configuration is ``--traversal bfs --optimizer cupy_batched_cholesky
--gpu-sampling`` (resident batched soft optimizer, hit-and-run, node fits and, for Rosenbrock and
the Gaussians, the oracle on the GPU); without ``--gpu-sampling`` its sampling, oracle and node
fits stay on the CPU.
``--skip-reference`` / ``--skip-library`` run one side only. This library's ART alone also runs
under ``mpiexec`` (``--skip-reference``; ``--library-work-stealing`` enables stealing); rank 0
prints.

Both sides time the same thing. Under the reference's ``--warmup`` (its default; ``--no-warmup``
turns it off for both), each side first builds the same tree to depth 1 in the same process,
which loads its compiled kernels and allocates its workspaces, and ``build_seconds`` then times
only the full build that follows: the reference's own ``build_seconds``, and this library's
``AdaptiveSurrogate.train``. ``warmup_seconds`` reports the warm-up (``null`` without one).

On the GPU, this library's ART evaluates Rosenbrock, Gaussian and Gaussian-mixture targets with the
reference's own GPU oracle (``_device_oracle``), as the reference does with ``--gpu-sampling``;
other targets, or ``--library-host-oracle``, evaluate on the host.

Leaf degree 1 maps to ``affine_lsq`` and degree 2 to ``quadratic_lsq`` (both with an
intercept). Refuses other degrees, ART leaves without an intercept, error metrics other than
``max_pointwise_relative`` and relative-error floors other than 1e-12, which this library's
ART does not implement. Prints one JSON line per method (prefixed ``COMPARE``, methods
``"reference ART"`` then ``"this library's ART"``), then the resolved configurations (one
``CONFIG`` line); the reference's line records the sampler, optimizer and traversal it ran with.
Oracle counts are reported as each method counts them: this library's include its centroid
evaluations when the split strategy needs ``f(c)`` (the default covariance-Hessian split does).
"""

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))

from src import IS_CUPY_BACKEND, to_host, xp  # noqa: E402
from src.config import ARTSettings, TrainingConfig  # noqa: E402
from src.core.evaluation import Evaluator  # noqa: E402
from src.infra.backend import MPI  # noqa: E402
from src.surrogate import AdaptiveSurrogate  # noqa: E402


def _device_oracle(target, d: int):
    """
    The benchmark on the GPU through the reference ART's own oracle workspace (Rosenbrock,
    Gaussian and Gaussian mixture, with their offsets), as the reference evaluates it with
    ``--gpu-sampling``; None for other targets or on NumPy. Points go through in chunks of a
    fixed size, padded, so every call has the same shape and a point's value never depends on
    the other points of its batch.
    """
    if not IS_CUPY_BACKEND or not callable(getattr(target, "cuda_oracle_spec", None)):
        return None
    import cupy as cp
    from art._cuda_oracles import CudaOracleWorkspace

    n = 1 << 16
    try:
        ws = CudaOracleWorkspace(target, 1, n, d, cp.cuda.get_current_stream())
    except ValueError:
        return None
    X_buf, y_buf, inherited = cp.zeros((1, n, d)), cp.empty((1, n)), np.zeros(1, dtype=np.int32)

    def f(x):
        x = cp.asarray(x, dtype=cp.float64)
        out = cp.empty(int(x.shape[0]))
        for s in range(0, int(x.shape[0]), n):
            m = min(n, int(x.shape[0]) - s)
            X_buf[0, :m] = x[s : s + m]
            X_buf[0, m:] = 0.0
            ws.evaluate_new(X_buf, y_buf, inherited)
            out[s : s + m] = y_buf[0, :m]
        return out[:, None]

    return f


class _LibraryARTModel:
    """The reference ART's evaluator only needs ``predict``; route on the active backend, return host values."""

    def __init__(self, model: AdaptiveSurrogate):
        self.model = model

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred, _ = self.model.predict_route_local(xp.asarray(X, dtype=xp.float64), batch_size=100_000)
        return np.asarray(to_host(pred))[:, 0]


def _summary(evaluation, leaves: int, depth: int, queries: int, seconds: float, extra: dict) -> dict:
    m = evaluation.metrics
    q = evaluation.pointwise_relative_quantiles
    return {
        "test_relative_l2": m["test_relative_l2_error"],
        "median_pointwise_rel": m["test_median_pointwise_relative_error"],
        "q95": float(q[0.95]), "q99": float(q[0.99]),
        "max_pointwise_rel": m["test_max_pointwise_relative_error"],
        "frac_pointwise_rel_gt_tol": extra.pop("frac_gt_tol"),
        "leaves": leaves, "max_depth": depth, "oracle_queries": queries, "build_seconds": seconds, **extra,
    }  # fmt: skip


def main() -> None:
    own = argparse.ArgumentParser(description=__doc__, add_help=False)
    own.add_argument("--art-path", type=Path, required=True)
    own.add_argument("--skip-reference", action="store_true")
    own.add_argument("--skip-library", action="store_true")
    own.add_argument("--library-work-stealing", action="store_true", help="this library's ART under mpiexec")
    own.add_argument("--library-split", default=None, help="split strategy component (default: the mode's)")
    own.add_argument("--library-roots", default="box", choices=("box", "grid", "voronoi"))
    own.add_argument("--library-validation", type=int, default=0)
    own.add_argument("--library-walk-steps", type=int, default=20)
    own.add_argument("--library-host-oracle", action="store_true",
                     help="evaluate the benchmark on the host for this library's ART even where the GPU can")
    own.add_argument("--library-search", default="soft", choices=("gap", "bins", "soft"))
    own.add_argument("--library-affine-search-from", type=int, default=None,
                     help="ARTSettings.affine_search_from (default: its default); 0: never")
    own.add_argument("--library-soft-iters", type=int, default=None, help="soft split search iterations (default: the reference's --max-iters)")
    mine, art_argv = own.parse_known_args()
    sys.path.insert(0, str(mine.art_path.resolve()))

    from art.domain import BoxDomain
    from examples.tree_benchmark_helpers import (
        build_tree_benchmark,
        evaluate_tree_benchmark,
    )
    from examples.tree_high_dim_benchmark import (
        BENCHMARK_DEFAULT_INTERVALS,
        make_benchmark_target,
        parse_args,
        validate_args,
    )

    from art.sampling import sample_uniform_box

    warnings.simplefilter("ignore")
    args = parse_args(art_argv)
    validate_args(args)
    # This library's ART fits affine or quadratic leaves to a pointwise relative rule; any other
    # reference setting would compare two different problems.
    # Degree 1 is affine_lsq, degree 2 quadratic_lsq (both with an intercept: the reference
    # always fits one for degree 1, and for degree 2 unless --no-leaf-bias); this library's
    # ART fixes the relative-error floor at 1e-12.
    bias = True if args.leaf_degree == 1 else args.leaf_bias
    if args.leaf_degree not in (1, 2) or not bias or args.error_metric != "max_pointwise_relative" \
            or args.relative_error_floor != 1e-12:  # fmt: skip
        raise SystemExit(
            f"art_comparison needs --leaf-degree 1 or 2 with an intercept, --error-metric "
            f"max_pointwise_relative and --relative-error-floor 1e-12 (got {args.leaf_degree}, "
            f"bias={bias}, {args.error_metric!r}, {args.relative_error_floor}): this library's "
            "ART fits affine or quadratic leaves against the pointwise relative tolerance with that floor"
        )
    leaf_model = {1: "affine_lsq", 2: "quadratic_lsq"}[args.leaf_degree]
    low, high = BENCHMARK_DEFAULT_INTERVALS[args.benchmark]
    low = low if args.domain_low is None else args.domain_low
    high = high if args.domain_high is None else args.domain_high
    domain = BoxDomain.hypercube(args.dimension, low, high)
    n_test = args.dimension * 10_000 if args.n_test is None else args.n_test
    target, _ = make_benchmark_target(args, domain)
    tol = args.error_tolerance

    def uniform(n, rng):
        return sample_uniform_box(domain.bounds, n, random_state=rng)

    def evaluate(model):
        evaluation = evaluate_tree_benchmark(
            model, target, domain, n_test=n_test, error_metric=args.error_metric,
            relative_error_floor=args.relative_error_floor, random_state=args.test_seed,
            batch_size=args.test_batch_size, point_sampler=uniform,
        )  # fmt: skip
        rng = np.random.default_rng(args.test_seed)
        X = uniform(n_test, rng)
        y = np.asarray(target(X), dtype=float).reshape(-1)
        rel = np.abs(model.predict(X) - y) / np.maximum(np.abs(y), args.relative_error_floor)
        return evaluation, float(np.mean(rel > tol))

    common = {"benchmark": args.benchmark, "dimension": args.dimension, "tolerance": tol, "n_test": n_test}
    comm = MPI.COMM_WORLD
    if comm.Get_size() > 1 and not mine.skip_reference:
        raise SystemExit("the reference ART runs in one process: pass --skip-reference under mpiexec")
    if not mine.skip_reference:
        run = build_tree_benchmark(args, domain, target)
        evaluation, frac = evaluate(run.tree)
        from art.tree import LeafNode

        statuses = {}
        for node in run.tree.iter_nodes():
            if isinstance(node, LeafNode):
                statuses[str(node.status)] = statuses.get(str(node.status), 0) + 1
        print("COMPARE " + json.dumps({"method": "reference ART", **common, **_summary(
            evaluation, run.tree.num_leaves(), run.tree.max_depth(), int(run.build_result.oracle_queries),
            run.build_seconds,
            {"frac_gt_tol": frac, "warmup_seconds": run.warmup_seconds, "terminal_reasons": statuses,
             "art_config": {"sampler": args.sampler, "optimizer": args.optimizer, "traversal": args.traversal}},
        )}), flush=True)  # fmt: skip
    if mine.skip_library:
        return

    def f_host(x):
        return xp.asarray(np.asarray(target(np.asarray(to_host(x))), dtype=np.float64).reshape(-1, 1))

    f = (None if mine.library_host_oracle else _device_oracle(target, args.dimension)) or f_host

    n_root = math.ceil(args.sample_multiplier * (args.dimension + 1))
    X0 = uniform(n_root, np.random.default_rng(args.seed))
    config = TrainingConfig(
        algorithm="art", domain=(domain.bounds[:, 0], domain.bounds[:, 1]), rtol=tol, error_metric="pointwise",
        max_levels=args.max_depth, seed=args.seed, use_work_stealing=mine.library_work_stealing,
        split_strategy=mine.library_split,
        num_initial_clusters=max(1, 2 ** args.dimension), local_model=leaf_model,
        art=ARTSettings(roots=mine.library_roots, sample_multiplier=args.sample_multiplier,
                        validation_samples=mine.library_validation, walk_steps=mine.library_walk_steps,
                        split_search=mine.library_search,
                        # the reference's search: its gate moves in the normalized points, and its bank has no moment directions
                        soft_coordinates="raw", moment_directions=False,
                        **({} if mine.library_affine_search_from is None else
                           {"affine_search_from": mine.library_affine_search_from or None}),
                        soft_iters=args.max_iters if mine.library_soft_iters is None else mine.library_soft_iters),
    )  # fmt: skip
    warmup_seconds = None
    if args.warmup:
        comm.Barrier()
        t = time.perf_counter()
        AdaptiveSurrogate().train(X0, replace(config, max_levels=min(config.max_levels, 1)), Evaluator(f_fn=f))
        warmup_seconds = time.perf_counter() - t
    model = AdaptiveSurrogate()
    comm.Barrier()
    t = time.perf_counter()
    model.train(X0, config, Evaluator(f_fn=f))
    seconds = time.perf_counter() - t
    if comm.Get_rank() != 0:
        return
    # The resolved components (local model, acceptance, split strategy and their settings), not the request.
    # "effective" states what both methods actually ran where a requested flag or a
    # registered component name says otherwise (ART forces the intercept for degree 1;
    # this library's ART samples by hit-and-run unless art.sampling says convex_combination,
    # whatever the generic sampler component is).
    effective = {
        "reference": {"leaf_degree": args.leaf_degree, "leaf_include_bias": bias, "error_metric": args.error_metric,
                      "relative_error_floor": args.relative_error_floor, "sampler": args.sampler},
        "library_art": {"leaf_model": leaf_model, "sampling": config.art.sampling,
                        "oracle": "host" if f is f_host else "gpu (the reference's CudaOracleWorkspace)",
                        "acceptance": "pointwise", "relative_error_floor": 1e-12,
                        "split_search": config.art.split_search, "roots": config.art.roots},
    }  # fmt: skip
    print("CONFIG " + json.dumps({"effective": effective,
                                  "reference_requested": {k: v for k, v in sorted(vars(args).items()) if not callable(v)},
                                  "library_art": {"art": config.resolved_art().__dict__, **model.config["components"]}},
                                 default=str), flush=True)  # fmt: skip
    evaluation, frac = evaluate(_LibraryARTModel(model))
    depth = int(max(int(p).bit_length() - 1 for p in model.art_leaves["locational_code"]))
    print("COMPARE " + json.dumps({"method": "this library's ART", **common, **_summary(
        evaluation, int(model.N_src), depth, int(model.profiling_stats["total_f_evals"]), seconds,
        {"frac_gt_tol": frac, "warmup_seconds": warmup_seconds,
         "terminal_reasons": model.leaf_status_counts()["terminal_reason"],
         "split_strategy": model.config["components"]["split_strategy"]["name"],
         "split_search": mine.library_search, "art_counters": model.profiling_stats.get("art", {})},
    )}), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
