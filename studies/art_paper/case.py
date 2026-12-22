"""
One case of the ART paper's study through the library's public API: train ART from one box root
with no initial sample, predict on the fixed test set and at the tree's training points, and write
one result JSON.

    python -m studies.art_paper.case --case '<Case as JSON>' --out <result.json>

The training columns are the final tree's errors at its training points: every point ART's sampler
drew (each is drawn once, then inherited by the children of its node), recorded as the plan's
``augment_clusters`` returns it. The oracle's other queries, one at each node's centre for the
Hessian-informed split direction, count among the queries but are not training points. The test
columns are the tree's errors on uniform test points. Both are pointwise
relative errors |f - f_hat| / |f| (quantiles and maximum) and the relative L2 error
||f - f_hat|| / ||f||. A case that fails still writes its result, with the failure's class and the
stage it reached; one that the system kills cannot, and the runner records it instead.

Run it under an MPI launcher for a case with ranks > 1 (SURROGATE_MPI=on): every rank trains and
records the training points of the nodes it builds, and rank 0 gathers them, predicts (the
prediction is collective), measures and writes.
"""

import argparse
import contextlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studies.art_paper import spec  # noqa: E402
from studies.common.results import (  # noqa: E402
    SCHEMA,
    art_leaves,
    device_peak_gib,
    failure_class,
    fixed_test_points,
    jsonable,
    portable,
    provenance,
    write_json,
)

QUANTILES = (0.5, 0.9, 0.95, 0.99)
# The training errors are measured on at most this many training points (SystematicSample).
TRAINING_SAMPLE_ROWS = 2_000_000


def functions(name: str):
    """The study function, shifted so its minimum on the domain is spec.SHIFTED_MINIMUM."""
    if name == "rosenbrock":
        from src.problems.rosenbrock import rosenbrock

        shift = spec.SHIFTED_MINIMUM - spec.FUNCTIONS[name].minimum
        return lambda X: rosenbrock(X, a=100.0) + shift
    if name == "gaussian_mixture":
        from src.problems import gaussian_mixture

        return gaussian_mixture
    shift = spec.SHIFTED_MINIMUM - spec.FUNCTIONS[name].minimum
    if name == "wave":
        from src.problems.wave import wave

        return lambda X: wave(X) + shift
    if name == "crease":
        return lambda X: crease(X) + shift
    if name == "near_ridge":
        return lambda X: near_ridge(X) + shift
    if name == "gaussian_ridge":
        return gaussian_ridge
    if name == "curved_ridge":
        return lambda X: curved_ridge(X) + shift
    if name == "dixon_price":
        from src.problems.dixon_price import dixon_price

        return lambda X: dixon_price(X) + shift
    if name == "rastrigin":
        from src.problems.rastrigin import rastrigin

        return lambda X: rastrigin(X) + shift
    raise ValueError(f"unknown function {name!r}")


def crease_planes(d: int) -> np.ndarray:
    """The crease function's W (2, d), orthonormal rows, fixed per d (never drawn from a run's seed)."""
    return np.linalg.qr(np.random.default_rng(0).normal(size=(d, 2)))[0].T


def crease(X, eps: float = spec.CREASE_WIDTH):
    """1/2 sum_k s((W x)_k), s(t) = sqrt(t^2 + eps^2) - eps: smooth, creased along (W x)_k = 0; eps = 0 is the kink 1/2 sum_k |(W x)_k|."""
    from array_api_compat import array_namespace

    xp = array_namespace(X)
    G = X @ xp.asarray(crease_planes(X.shape[1]).T)
    return 0.5 * xp.sum(xp.sqrt(G * G + eps * eps) - eps, axis=1)[:, None]


def gaussian_ridge_planes(d: int) -> np.ndarray:
    """The Gaussian ridge's W (min(GAUSSIAN_RIDGE_K, d), d), orthonormal rows, fixed per d."""
    return np.linalg.qr(np.random.default_rng(0).normal(size=(d, min(spec.GAUSSIAN_RIDGE_K, d))))[0].T


def wave_frame(d: int) -> np.ndarray:
    """The wave's direction q and a unit r orthogonal to it, as rows (2, d); r is fixed per d (never drawn from a run's seed)."""
    from src.problems.wave import get_random_direction

    q = get_random_direction(d, np.float64)
    r = np.random.default_rng(1).normal(size=d)
    r -= (r @ q) * q
    return np.stack([q, r / np.linalg.norm(r)])


def near_ridge(X):
    """The wave cos(2 q^T x) + 1.5 plus NEAR_RIDGE_DELTA * 3 |(I - q q^T) x|^2 / (d - 1), whose mean over [-1, 1]^d is the delta."""
    from array_api_compat import array_namespace

    from src.problems.wave import wave

    xp = array_namespace(X)
    d = X.shape[1]
    q = xp.asarray(wave_frame(d)[0])
    off = X - (X @ q)[:, None] * q[None, :]
    return wave(X) + spec.NEAR_RIDGE_DELTA * 3.0 / (d - 1) * xp.sum(off * off, axis=1)[:, None]


def gaussian_ridge(X):
    """1 + exp(-|W x|^2) for the orthonormal rows W of gaussian_ridge_planes: a ridge with min(4, d) active coordinates."""
    from array_api_compat import array_namespace

    xp = array_namespace(X)
    G = X @ xp.asarray(gaussian_ridge_planes(X.shape[1]).T)
    return 1.0 + xp.exp(-xp.sum(G * G, axis=1))[:, None]


def curved_ridge(X):
    """cos(2 t) + 1.5 with t = q^T x + CURVED_RIDGE_C (r^T x)^2: locally a ridge along q + 2 c (r^T x) r, globally in span(q, r)."""
    from array_api_compat import array_namespace

    xp = array_namespace(X)
    G = X @ xp.asarray(wave_frame(X.shape[1]).T)
    t = G[:, 0] + spec.CURVED_RIDGE_C * G[:, 1] ** 2
    return (xp.cos(2.0 * t) + 1.5)[:, None]


def active_basis(name: str, d: int) -> np.ndarray | None:
    """
    Orthonormal rows spanning the function's active subspace, or None where it has no proper one. The near-ridge's
    is q, which carries all but its small off-ridge term; the curved ridge's is span(q, r), where its local
    direction turns.
    """
    if name in ("wave", "near_ridge"):
        return wave_frame(d)[:1]
    if name == "crease":
        return crease_planes(d)
    if name == "gaussian_ridge":
        return gaussian_ridge_planes(d)
    if name == "curved_ridge":
        return wave_frame(d)
    return None


def subspace_recovery(surrogate, name: str, d: int) -> dict | None:
    """
    How closely the tree's split normals lie in the active subspace: the angle between each normal ``a`` and
    the subspace, arccos |B a| for orthonormal rows B, in degrees. The normals are stored in the normalized
    coordinates u, which on a cube domain differ from x by one scale, so the angles are those in x.
    """
    from src import to_host

    B = active_basis(name, d)
    if B is None or surrogate.routing is None:
        return None
    normals = np.asarray(to_host(surrogate.routing.normal))
    normals = normals[np.linalg.norm(normals, axis=1) > 0]
    if normals.shape[0] == 0:
        return {"splits": 0}
    cos = np.clip(np.linalg.norm(normals @ B.T, axis=1) / np.linalg.norm(normals, axis=1), 0.0, 1.0)
    angle = np.degrees(np.arccos(cos))
    return {"splits": int(angle.size), "k": int(B.shape[0]), "median_deg": float(np.median(angle)),
            "q90_deg": float(np.quantile(angle, 0.9)), "within_10deg": float(np.mean(angle <= 10.0))}  # fmt: skip


class SystematicSample:
    """
    The rows, over a whole run of ``add`` calls, whose run-wide index is a multiple of ``stride``;
    the stride doubles (keeping every second kept row) whenever more than ``rows`` are held, so the
    sample stays systematic over the run and its size bounded.
    """

    def __init__(self, rows: int = TRAINING_SAMPLE_ROWS):
        self.rows, self.stride, self.seen = rows, 1, 0
        self.kept: list[np.ndarray] = []

    def add(self, X) -> None:
        from src import to_host

        n = int(X.shape[0])
        take = np.arange((-self.seen) % self.stride, n, self.stride)
        self.seen += n
        if len(take):
            self.kept.append(np.asarray(to_host(X))[take])
        while sum(len(x) for x in self.kept) > self.rows:
            # the first kept row has index 0, so every second one is a multiple of the doubled stride
            self.kept = [np.concatenate(self.kept)[::2]]
            self.stride *= 2

    def points(self) -> np.ndarray | None:
        return np.concatenate(self.kept) if self.kept else None


def merge_samples(samples: list[SystematicSample], rows: int = TRAINING_SAMPLE_ROWS) -> SystematicSample:
    """
    One sample of several streams (the ranks'), each sampled at its own power-of-two stride, holding at
    most ``rows`` rows: thinning each stream to a common stride keeps every stride-th point of every
    stream, so the merge stays systematic. When the streams together fit, it holds every point.
    """
    merged = SystematicSample(rows=rows)
    merged.stride = max(x.stride for x in samples)
    merged.seen = sum(x.seen for x in samples)
    merged.kept = [x.points()[:: merged.stride // x.stride] for x in samples if x.kept]
    while sum(len(x) for x in merged.kept) > rows:
        merged.kept = [x[::2] for x in merged.kept]  # each stream's first kept row has index 0
        merged.stride *= 2
    return merged


def thin_for_merge(sample: SystematicSample, sizes: list[tuple[int, int]]) -> None:
    """
    Thin ``sample`` in place to the stride ``merge_samples`` picks for samples of these (stride, kept
    rows) sizes, so merging the thinned samples keeps the same rows as merging the originals.
    """
    stride = max(s for s, _ in sizes)
    while sum(-(-n // (stride // s)) for s, n in sizes) > sample.rows:  # len(x[::k]) = ceil(n / k)
        stride *= 2
    if sample.kept:
        sample.kept = [sample.points()[:: stride // sample.stride]]
    sample.stride = stride


def gather_samples(sample: SystematicSample) -> SystematicSample | None:
    """
    Every rank's sample merged on rank 0; None on the other ranks. Each rank thins its sample first, so
    at most ``rows`` rows travel in all: sending every rank's full sample (up to ``rows`` each)
    overflows MPI's 32-bit message counts on large runs.
    """
    from src.infra.backend import MPI

    comm = MPI.COMM_WORLD
    thin_for_merge(sample, comm.allgather((sample.stride, sum(len(x) for x in sample.kept))))
    samples = comm.gather(sample, root=0)
    return merge_samples(samples) if samples is not None else None


@contextlib.contextmanager
def recording_training_points(sample: SystematicSample):
    """Feed every point ART's sampler draws during the block to ``sample``."""
    import src.art.plan as art_plan

    draw = art_plan.augment_clusters

    def recorded(*args, **kwargs):
        aug = draw(*args, **kwargs)
        if aug.X_new is not None:
            sample.add(aug.X_new)
        return aug

    art_plan.augment_clusters = recorded  # the name ARTPlan.process_batch calls
    try:
        yield
    finally:
        art_plan.augment_clusters = draw


def relative_errors(pred, true) -> dict:
    """Pointwise relative errors (quantiles, maximum) and the relative L2 error of one prediction."""
    from src import to_host

    p, t = np.asarray(to_host(pred), dtype=float).ravel(), np.asarray(to_host(true), dtype=float).ravel()
    rel = np.abs(p - t) / np.abs(t)
    out = {f"q{round(100 * q)}": float(np.quantile(rel, q)) for q in QUANTILES}
    out |= {"max": float(np.max(rel)), "rel_l2": float(np.linalg.norm(p - t) / np.linalg.norm(t)), "n": int(t.size)}
    return out


def train(case: dict, f):
    """A trained ART AdaptiveSurrogate and its training time."""
    from src.config import ARTSettings, TrainingConfig
    from src.core.evaluation import Evaluator
    from src.surrogate import AdaptiveSurrogate

    d, (lo, hi) = case["d"], spec.FUNCTIONS[case["function"]].domain
    local_model, overrides = spec.METHODS[case["method"]]
    config = TrainingConfig(algorithm="art", rtol=case["tol"], error_metric=spec.ERROR_METRIC,
                            local_model=local_model, domain=((lo,) * d, (hi,) * d),
                            max_levels=spec.MAX_LEVELS, seed=case["seed"], art=ARTSettings(**(spec.ART | overrides)))  # fmt: skip
    surrogate = AdaptiveSurrogate()
    t = time.perf_counter()
    surrogate.train(np.empty((0, d)), config, Evaluator(f_fn=f))
    return surrogate, time.perf_counter() - t


def run_case(case: dict, out: Path, n_test: int | None = None) -> dict:
    """Run ``case`` (Case.as_dict()) and write its result to ``out`` on rank 0; returns the result."""
    from src import get_mpi_rank, get_mpi_size, to_device
    from src.infra.backend import MPI

    rank, size = get_mpi_rank(), get_mpi_size()
    t0 = time.perf_counter()
    result = {"schema": SCHEMA, "case": case, "status": "running", "stage": "setup", "failure": None}
    peak_device = 0.0
    try:
        result["provenance"] = provenance() if rank == 0 else None
        local_model, overrides = spec.METHODS[case["method"]]
        result["settings"] = {"art": spec.ART | overrides, "error_metric": spec.ERROR_METRIC, "local_model": local_model,
                              "max_levels": spec.MAX_LEVELS, "shifted_minimum": spec.SHIFTED_MINIMUM,
                              "domain": spec.FUNCTIONS[case["function"]].domain, "ranks": size}  # fmt: skip
        f = functions(case["function"])
        d = case["d"]
        result["stage"] = "training"
        # every rank may hold the whole limit, since one rank can build most of the nodes; the merge thins to it
        sample = SystematicSample()
        with recording_training_points(sample):
            surrogate, train_s = train(case, f)
        peak_device = device_peak_gib(peak_device)
        ps = surrogate.profiling_stats
        sample = gather_samples(sample)

        result["stage"] = "prediction"
        X_test = Y_test = X_train = None
        if rank == 0:
            X_test = to_device(fixed_test_points(spec.TEST_SEED, case["function"], d, spec.FUNCTIONS[case["function"]].domain,
                                                 n_test or spec.TEST_POINTS_PER_D * d))  # fmt: skip
            Y_test = f(X_test)
            X_train = to_device(sample.points())
        t = time.perf_counter()
        pred, _ = surrogate.predict(query_points=X_test)
        predict_s = time.perf_counter() - t
        pred_train, _ = surrogate.predict(query_points=X_train)
        peak_device = device_peak_gib(peak_device)

        if rank == 0:
            result |= {
                "queries": ps.get("total_f_evals"), "training_points": sample.seen, "leaves": int(surrogate.N_src),
                "num_levels": ps.get("num_levels"), "converged": bool(surrogate.converged),
                "train_s": train_s, "oracle_s": ps.get("time_oracle"), "predict_s": predict_s,
                "us_per_query": 1e6 * predict_s / int(X_test.shape[0]),
                "train": relative_errors(pred_train, f(X_train)) | {"sampled_every": sample.stride},
                "test": relative_errors(pred, Y_test),
                "art": art_leaves(surrogate, X_test), "counters": ps.get("art"),
                "subspace": subspace_recovery(surrogate, case["function"], d),
                "level_stats": json.loads(json.dumps(ps.get("level_stats", []), default=float)),
                "effective_config": json.loads(json.dumps(ps.get("effective_config", {}), default=str)),
            }  # fmt: skip
        result["status"], result["stage"] = "done", "done"
    except Exception as err:  # every failure ends this case alone, with its class written down
        result["status"] = "failed"
        result["failure"] = {"class": failure_class(err), "type": type(err).__name__,
                             "message": portable(str(err))[:2000], "traceback": portable(traceback.format_exc())[-4000:]}  # fmt: skip
        with contextlib.suppress(Exception):
            peak_device = device_peak_gib(peak_device)
    result["wall_s"] = time.perf_counter() - t0
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    # a rank that failed alone may leave the others waiting in a collective; the runner's time limit ends the case
    hosts = MPI.COMM_WORLD.gather(host, root=0) if result["status"] == "done" else [host]
    if rank == 0:
        result["memory"] = {"host_peak_gib": sum(hosts), "host_peak_gib_per_rank": max(hosts), "device_peak_gib": peak_device}
        write_json(out, result, default=jsonable)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="the Case as JSON (Case.as_dict())")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-test", type=int, default=None, help="test points (default: spec.TEST_POINTS_PER_D * d)")
    a = parser.parse_args()
    result = run_case(json.loads(a.case), a.out, a.n_test)
    sys.exit(0 if result["status"] == "done" else 3)


if __name__ == "__main__":
    main()
