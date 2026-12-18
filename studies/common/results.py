"""
What every study's case records beside its own measurements: atomic result files, provenance,
failure classes, portable messages, device memory, error metrics and fixed test sets.
"""

import contextlib
import json
import os
import platform
import re
import subprocess
import sys
import zlib
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# The schema of a result file; the runner writes the same one for a case that could not write its own.
SCHEMA = 1
# The settings that change a run, by name: a wildcard would also catch variables holding paths.
ENVIRONMENT = ("SURROGATE_DEVICE", "SURROGATE_MPI", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def write_json(path: Path, data: dict, default=None) -> None:
    """Write ``data`` atomically, so a run or collect sharing the folder never reads half a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=default))
    tmp.replace(path)


def read_result(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def jsonable(o):
    """A NumPy or CuPy scalar as a float, anything else as its text: the result files' fallback encoder."""
    return float(o) if hasattr(o, "__float__") else str(o)


def fixed_test_points(seed: int, name: str, d: int, domain: tuple[float, float], n: int) -> np.ndarray:
    """The test set of (function, d) drawn from the study's ``seed`` and the pair, never from a run's, so every run of the pair is scored on the same points."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode()), d])
    return rng.uniform(domain[0], domain[1], size=(n, d))


def provenance() -> dict:
    """The commit, the machine and the library versions this run used (no host name)."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    libs = {}
    for name in ("numpy", "scipy", "numba", "cupy-cuda12x", "cupy", "mpi4py", "psutil"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            libs[name] = metadata.version(name)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.lower().startswith(("model name", "cpu model"))), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()  # fmt: skip
    import psutil

    from src import IS_CUPY_BACKEND

    gpu = None
    if IS_CUPY_BACKEND:
        import cupy

        props = cupy.cuda.runtime.getDeviceProperties(0)
        gpu = {"name": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
               "memory_gib": props["totalGlobalMem"] / 2**30, "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion()}  # fmt: skip
    return {
        "commit": git("rev-parse", "HEAD"), "tracked_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(), "libraries": libs, "machine": platform.machine(), "cpu": cpu,
        "cores": os.cpu_count(), "ram_gib": psutil.virtual_memory().total / 2**30, "gpu": gpu,
        "environment": {k: os.environ[k] for k in ENVIRONMENT if k in os.environ},
    }  # fmt: skip


def failure_class(err: BaseException) -> str:
    """The class the tables report a failed case under."""
    # cupy.cuda.memory.OutOfMemoryError (named, so CuPy is not imported) subclasses MemoryError: test it first
    if type(err).__name__ == "OutOfMemoryError":
        return "device_out_of_memory"
    if isinstance(err, MemoryError):
        return "host_memory_guard"
    return "error"


def portable(text: str) -> str:
    """``text`` without this machine's paths: the repository, the Python installs, the home folder and the user name."""
    prefixes = {str(ROOT): "<repo>", sys.prefix: "<python>", sys.base_prefix: "<python>", str(Path.home()): "~"}
    for prefix in sorted(prefixes, key=len, reverse=True):
        text = text.replace(prefix, prefixes[prefix])
    user = os.environ.get("USER") or os.environ.get("LOGNAME")
    return re.sub(rf"/{re.escape(user)}(?=/|\b)", "/<user>", text) if user else text


def device_peak_gib(peak: float) -> float:
    """The larger of ``peak`` and the bytes CuPy's pool holds now (0 on NumPy)."""
    from src import IS_CUPY_BACKEND, xp

    return max(peak, xp.get_default_memory_pool().total_bytes() / 2**30) if IS_CUPY_BACKEND else 0.0


def scores(preds, gt, outside, atol, rtol) -> dict:
    """compute_error_metrics of one prediction, with p_o (%), as plain JSON."""
    from src import xp
    from src.surrogate import compute_error_metrics

    m = compute_error_metrics(preds, gt, outside, atol=atol, rtol=rtol)
    m["p_o"] = float(100.0 * xp.mean(outside))
    return json.loads(json.dumps(m, default=float))


def art_leaves(surrogate, X_test) -> dict | None:
    """
    An ART model's leaves by terminal reason, and the percentage of test points routed to a leaf that
    stopped above the tolerance (at the depth limit, or with no admissible split); None for AFINNI.
    """
    from src import to_host
    from src.art import TERMINAL_REASONS

    if surrogate.routing is None:
        return None
    reason = to_host(surrogate.route_details(X_test)["terminal_reason"])
    return {"terminal_reasons": surrogate.profiling_stats.get("terminal_reasons"),
            "p_unaccepted": float(100.0 * np.mean(reason != TERMINAL_REASONS.index("accepted")))}  # fmt: skip
