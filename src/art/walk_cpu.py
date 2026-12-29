"""
The hit-and-run walk of ``src.art.sampling`` on the CPU (Numba), in its own module so that its
compiled code is cached on disk and reused: a jitted closure gets a new cache entry, and a new compilation, in every
process. Numba renews an entry when this file changes, so whatever comes from another module is an argument.
"""

import numba as nb
import numpy as np


@nb.njit(cache=True, error_model="numpy")  # IEEE inf/NaN on division by zero, as NumPy and CUDA
def mix(z, m1, m2):  # pragma: no cover - compiled
    """The splitmix64 finalizer (``rng._mix64``), with its multipliers ``rng.MIX1`` and ``rng.MIX2``."""
    z = (z ^ (z >> np.uint64(30))) * m1
    z = (z ^ (z >> np.uint64(27))) * m2
    return z ^ (z >> np.uint64(31))


@nb.njit(cache=True, error_model="numpy")  # IEEE inf/NaN on division by zero, as NumPy and CUDA
def hr_walk_cpu(U, bad, labels, draw, keys, cons_all, root, lo_all, hi_all, C, d, h, R, q, coordinate, t_from, t_to,
                block, base, tag, m1, m2, tol):  # pragma: no cover - compiled  # fmt: skip
    """
    ``hr_walk`` (kernels/hit_and_run.cu) as a serial loop over chains: the same direction, chords,
    feasibility checks and counter-stream uniforms, statement for statement, so CPU and GPU walks
    agree up to rounding. Serial because most calls are small batches, for which starting a parallel
    region costs more than it saves.
    """
    g = np.empty(d)
    r = np.empty(2 * q + 2)
    for i in range(U.shape[0]):
        u = U[i]
        k, rt = labels[i], root[i]
        cons, lo, hi = cons_all[k], lo_all[rt], hi_all[rt]
        bd = False
        for t in range(t_from, t_to):
            ctr0 = draw[i] * block + base + t * (q + 1)
            for p in range(q + 1):
                z = mix(keys[k] ^ mix(np.uint64(ctr0 + p) + tag, m1, m2), m1, m2)
                r[2 * p] = (np.float64(z >> np.uint64(32)) + 0.5) * 2.3283064365386963e-10
                r[2 * p + 1] = (np.float64(z & np.uint64(0xFFFFFFFF)) + 0.5) * 2.3283064365386963e-10
            if coordinate:
                for j in range(d):
                    g[j] = 1.0 if j == t % d else 0.0
            else:
                for p in range(q):
                    radius, angle = np.sqrt(-2.0 * np.log(r[p])), 2.0 * np.pi * r[q + p]
                    g[p] = radius * np.cos(angle)
                    if q + p < d:
                        g[q + p] = radius * np.sin(angle)
                nn = 0.0
                for j in range(d):
                    nn += g[j] * g[j]
                nn = np.sqrt(nn)
                for j in range(d):
                    g[j] /= nn
            t_min, t_max = -np.inf, np.inf
            for j in range(d):
                a, c = (lo[j] - u[j]) / g[j], (hi[j] - u[j]) / g[j]
                if coordinate and g[j] == 0.0:
                    a, c = -np.inf, np.inf
                lo_t, hi_t = np.fmin(a, c), np.fmax(a, c)
                t_min = lo_t if j == 0 else (np.nan if np.isnan(t_min) or np.isnan(lo_t) else max(t_min, lo_t))
                t_max = hi_t if j == 0 else (np.nan if np.isnan(t_max) or np.isnan(hi_t) else min(t_max, hi_t))
            up, dn = np.inf, -np.inf
            for kk in range(h):
                a = cons[kk]
                sdot, ag = 0.0, 0.0
                for j in range(d):
                    sdot += a[j] * u[j]
                    ag += a[j] * g[j]
                slack = a[d] - sdot
                if slack < -tol * (1.0 + abs(a[d])):
                    bd = True
                ratio = np.nan if np.isnan(slack) else max(slack, 0.0) / ag
                if ag > 0:
                    up = np.nan if np.isnan(up) or np.isnan(ratio) else min(up, ratio)
                elif ag < 0:
                    dn = np.nan if np.isnan(dn) or np.isnan(ratio) else max(dn, ratio)
            for rr in range(R):
                if rr == rt:
                    continue
                nrm, sdot, ag = 0.0, 0.0, 0.0
                for j in range(d):
                    nrm += (C[rr, j] - C[rt, j]) ** 2
                nrm = np.sqrt(nrm)
                for j in range(d):
                    nj = (C[rr, j] - C[rt, j]) / nrm
                    sdot += nj * (u[j] - C[rt, j])
                    ag += nj * g[j]
                slack = 0.5 * nrm - sdot
                if slack < -tol:
                    bd = True
                ratio = np.nan if np.isnan(slack) else max(slack, 0.0) / ag
                if ag > 0:
                    up = np.nan if np.isnan(up) or np.isnan(ratio) else min(up, ratio)
                elif ag < 0:
                    dn = np.nan if np.isnan(dn) or np.isnan(ratio) else max(dn, ratio)
            if h > 0 or R > 0:
                t_max = np.nan if np.isnan(t_max) or np.isnan(up) else min(t_max, up)
                t_min = np.nan if np.isnan(t_min) or np.isnan(dn) else max(t_min, dn)
            if not (np.isfinite(t_min) and np.isfinite(t_max) and t_min <= t_max):
                bd = True
            if not bd:
                step = t_min + (t_max - t_min) * r[2 * q]
                for j in range(d):
                    u[j] += step * g[j]
        for kk in range(h):  # the returned endpoint too
            a = cons[kk]
            sdot = 0.0
            for j in range(d):
                sdot += a[j] * u[j]
            if a[d] - sdot < -tol * (1.0 + abs(a[d])):
                bd = True
        for rr in range(R):
            if rr == rt:
                continue
            nrm, sdot = 0.0, 0.0
            for j in range(d):
                nrm += (C[rr, j] - C[rt, j]) ** 2
            nrm = np.sqrt(nrm)
            for j in range(d):
                sdot += ((C[rr, j] - C[rt, j]) / nrm) * (u[j] - C[rt, j])
            if 0.5 * nrm - sdot < -tol:
                bd = True
        bad[i] = bd
