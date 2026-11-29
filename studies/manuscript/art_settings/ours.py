"""
One of the study's ART cases with other ARTSettings, through the study's own run_case: the same
sample, tolerance rule and test points as the study's record of that case.

    PYTHONPATH=. python studies/manuscript/art_settings/ours.py FUNCTION D TOL METHOD SEED M ITERS OUT.json

M is ``sample_multiplier`` and ITERS ``soft_iters``. Each level's size is printed as the engine
starts it (``LEVEL nodes ... points ...``), so a run that runs out of memory still shows how its
tree grew; ``summarize.py`` reads those lines from the run's log.
"""

import resource
import sys
import time
from pathlib import Path

import src.engine.refinement as refinement
from studies.manuscript import spec
from studies.manuscript.case import run_case

function, d, tol, method, seed, m, iters, out = sys.argv[1:9]
d, tol, seed, m, iters = int(d), float(tol), int(seed), float(m), int(iters)


class LoggedQueue(refinement.ClusterQueueBuilder):
    """The engine sizes a level's successor at twice the level, so half the capacity is the level's own size."""

    def __init__(self, *a, capacity_pts, capacity_clusters, **kw):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"LEVEL nodes {capacity_clusters // 2} points {capacity_pts // 2} rss_peak_gib {peak:.2f} "
              f"t {time.perf_counter():.1f}", flush=True)  # fmt: skip
        super().__init__(*a, capacity_pts=capacity_pts, capacity_clusters=capacity_clusters, **kw)


refinement.ClusterQueueBuilder = LoggedQueue
experiment = "dimension" if function == "lorenz96" and d != 5 else "convergence"
case = spec.Case(function, d, "hessian", seed, *spec.sizes(d), tol=tol, method=method, experiments=(experiment,))
r = run_case({**case.as_dict(), "art": {"sample_multiplier": m, "soft_iters": iters}}, Path(out))
print(f"{case.key} m={m:g} iters={iters}: {r['status']} {(r.get('failure') or {}).get('class') or ''} "
      f"wall {r['wall_s']:.0f} s N {r.get('N')} N_c {r.get('N_c')}", flush=True)  # fmt: skip
