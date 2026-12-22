"""
The ART paper's study as data: every experiment's cases, from which the runner's order and the tables
follow. A setting is changed here and nowhere else.

Experiment 2 (convergence): ART with quadratic leaves and no kernel, on Rosenbrock shifted so its
minimum is 1, at d = 2, 3, 5, 10 and relative tolerances 0.5, 0.2, 0.1, and on src.problems' rotated
Gaussian mixture on [-1, 1]^d at tolerances 0.5, 0.2, 0.1, 0.05. The 5-D cases at each function's
tolerances are the convergence table; every case is in the dimension table, one column per tolerance.
The same grid runs again with the whitened soft search and the moment directions (DEVICE_METHODS, tagged
"device") on one process on the machine's device, so a GPU node builds it. ORDER adds the cases that measure the order of
convergence on every function (tagged "order", same methods and device): Experiment 3's functions, Dixon-Price and
Rastrigin at d = 2, 3, 5, 10 over four tolerances where they fit, and tighter tolerances for the first two functions.

Experiment 3 (structure): the same ART on functions with a known active subspace, embedded in [-1, 1]^d
by a fixed random rotation, so d grows at fixed k: src.problems' wave (k = 1) and the two-crease
function 1/2 sum_k s((W x)_k), s(t) = sqrt(t^2 + 0.2^2) - 0.2 (k = 2), with the Gaussian mixture
(approximately low-dimensional) and Rosenbrock (k = d) as references. Each runs in four arms: the soft
search in raw or whitened coordinates, with or without the moment directions, the residual pHd direction
and the affine slope (METHODS: the arms named phd and both), on one process on the machine's device, so
a GPU node measures it. Three more functions probe what a leaf
fitted in fewer coordinates could get wrong, in the raw and the whitened-with-moments arms only: the wave
plus a small quadratic off the ridge (a near-ridge), a Gaussian in k = 4 coordinates W x, and a curved
ridge whose active direction turns across the box (case.py has their formulas). Every function except Rosenbrock
also runs at d = 50 and 64 (the Gaussian mixture from d = 32), and Rosenbrock at d = 16, in the whitened-with-moments
arm only (STRUCTURE_HIGH_D).

Training stops a node when every point passes |f - f_hat| / |f| < tol (pointwise, rtol only: f >= 1,
so no floor is needed), and the tree starts from one box root with no initial sample, which queries
its own n = ceil(m p) points. Every case is built on RANKS[function][d] MPI ranks with one CPU thread
each.
"""

import math
from dataclasses import asdict, dataclass, field, replace


@dataclass(frozen=True)
class Function:
    """A test function: its name in the paper, its domain [lo, hi]^d, its minimum on it, and the dimensions and relative tolerances it runs at."""

    name: str
    domain: tuple[float, float]
    minimum: float
    dims: tuple[int, ...]
    tolerances: tuple[float, ...]


FUNCTIONS = {
    "rosenbrock": Function("Rosenbrock", (-2.0, 3.0), 0.0, (2, 3, 5, 10), (0.5, 0.2, 0.1)),
    # src.problems.gaussian_mixture: 1 plus two positive bumps, so 1 bounds it below and it needs no shift. It
    # stays within [1, 3] and its trees are small, so its tolerances go one step further.
    "gaussian_mixture": Function("Gaussian mixture", (-1.0, 1.0), 1.0, (2, 3, 5, 10), (0.5, 0.2, 0.1, 0.05)),
    # Experiment 3's ridge functions (not in Experiment 2): src.problems' wave, cos(2 q^T x) + 1.5 >= 0.5,
    # and the two-crease function, whose minimum 0 is at x = 0.
    "wave": Function("Wave", (-1.0, 1.0), 0.5, (), ()),
    "crease": Function("Crease", (-1.0, 1.0), 0.0, (), ()),
    # the wave (shifted like it) plus NEAR_RIDGE_DELTA times the mean-one quadratic 3 |(I - q q^T) x|^2 / (d - 1)
    "near_ridge": Function("Near-ridge", (-1.0, 1.0), 0.5, (), ()),
    # 1 + exp(-|W x|^2) with GAUSSIAN_RIDGE_K orthonormal rows W; it stays within (1, 2], so it needs no shift
    "gaussian_ridge": Function("Gaussian ridge", (-1.0, 1.0), 1.0, (), ()),
    # cos(2 t) + 1.5 with t = q^T x + CURVED_RIDGE_C (r^T x)^2, r orthogonal to q; minimum 0.5 like the wave
    "curved_ridge": Function("Curved ridge", (-1.0, 1.0), 0.5, (), ()),
    # src.problems' (x_1 - 1)^2 + sum_j j (2 x_j^2 - x_(j-1))^2 on Rosenbrock's box, and Rastrigin on its usual one; both have minimum 0
    "dixon_price": Function("Dixon-Price", (-2.0, 3.0), 0.0, (), ()),
    "rastrigin": Function("Rastrigin", (-5.12, 5.12), 0.0, (), ()),
}
# The order of convergence, with DEVICE_METHODS on the machine's device: per function, blocks of (dimensions, relative
# tolerances). Rastrigin stops at d = 3: its wells multiply about tenfold with each dimension, and each needs its own leaves.
ORDER = {
    "gaussian_mixture": (((2, 3, 5, 10), (0.02, 0.01)),),
    "rosenbrock": (((2, 3, 5), (0.05, 0.02)),),
    "wave": (((2, 3, 5, 10), (0.02, 0.01, 0.005, 0.002)),),
    "near_ridge": (((2, 3, 5, 10), (0.02, 0.01, 0.005, 0.002)),),
    "crease": (((2, 3, 5, 10), (0.05, 0.02, 0.01, 0.005)),),
    "curved_ridge": (((2, 3, 5, 10), (0.02, 0.01, 0.005, 0.002)),),
    "gaussian_ridge": (((2, 3, 5, 10), (0.05, 0.02, 0.01, 0.005)),),
    "dixon_price": (((2, 3, 5), (0.5, 0.2, 0.1, 0.05)), ((10,), (0.5, 0.2))),
    "rastrigin": (((2, 3), (0.5, 0.2, 0.1, 0.05)),),
}
# Experiment 2's grid again with these methods, on one process on the machine's device (a GPU node's card).
DEVICE_METHODS = ("art_quadratic_both",)
# Experiment 3's grid per function: (dimensions, relative tolerances, methods). Every case of a series is capped by
# the machine's case_timeout_h, and the runner skips a tolerance whose looser one ran out of time.
ALL_ARMS = ("art_quadratic", "art_quadratic_whitened", "art_quadratic_phd", "art_quadratic_both")
TWO_ARMS = ("art_quadratic", "art_quadratic_both")
STRUCTURE = {
    "wave": ((8, 16, 32), (0.01, 0.003), ALL_ARMS),
    "crease": ((8, 16, 32), (0.02, 0.01), ALL_ARMS),
    "gaussian_mixture": ((4, 8, 16), (0.1, 0.05), ALL_ARMS),
    "rosenbrock": ((3, 5, 8), (0.5, 0.2), ALL_ARMS),
    "near_ridge": ((8, 16, 32), (0.01, 0.003), TWO_ARMS),
    "gaussian_ridge": ((8, 16, 32), (0.02, 0.01), TWO_ARMS),
    "curved_ridge": ((8, 16, 32), (0.01, 0.003), TWO_ARMS),
}
# Experiment 3 beyond each function's STRUCTURE dimensions, in the whitened arm with the moment directions only, at its STRUCTURE
# tolerances: the raw arm already runs out of time at d = 16 or 32 on these functions, so it is not run here.
STRUCTURE_HIGH_D = {"wave": (50, 64), "crease": (50, 64), "gaussian_mixture": (32, 50, 64), "near_ridge": (50, 64),
                    "gaussian_ridge": (50, 64), "curved_ridge": (50, 64), "rosenbrock": (16,)}  # fmt: skip
CREASE_WIDTH = 0.2  # epsilon of s(t) = sqrt(t^2 + epsilon^2) - epsilon
# The off-ridge quadratic's mean over the box (its maximum is 3 d / (d - 1) times it), 0.3 % to 3 % of the near-ridge's
# values in [1, 3]: about the tolerances it runs at, so whether a leaf may ignore the other d - 1 directions depends on tau.
NEAR_RIDGE_DELTA = 0.01
GAUSSIAN_RIDGE_K = 4  # coordinates of the Gaussian ridge (min(4, d) in fewer dimensions)
# Curvature of the curved ridge: its active direction q + 2 c (r^T x) r turns by atan(2 c |r^T x|), about 30 degrees
# where |r^T x| is one standard deviation of a uniform point (0.58) and more toward the box's corners.
CURVED_RIDGE_C = 0.5
# Each function is shifted so its minimum is 1: a relative test |e| / |f| < tol then never divides by
# a value near zero, and needs no absolute floor.
SHIFTED_MINIMUM = 1.0
SEEDS = (0, 1)
CONVERGENCE_D = 5
# Uniform test points per dimension, drawn from TEST_SEED and the (function, d) pair, never from a run's seed.
TEST_POINTS_PER_D = 10_000
TEST_SEED = 20_261_218
# The ART methods by name: the leaf model of each and the ARTSettings it adds to ART. Experiment 2 uses
# art_quadratic; Experiment 3 uses all four on its first four functions and two on the others (STRUCTURE).
METHODS = {
    "art_quadratic": ("quadratic_lsq", {}),
    "art_quadratic_whitened": ("quadratic_lsq", {"soft_coordinates": "whitened"}),
    "art_quadratic_phd": ("quadratic_lsq", {"moment_directions": True}),
    "art_quadratic_both": ("quadratic_lsq", {"soft_coordinates": "whitened", "moment_directions": True}),
}
ERROR_METRIC = "pointwise"
MAX_LEVELS = 50
# ARTSettings fields the study sets; every other field keeps the library's default.
# The search is the plain one unless a method (METHODS) says otherwise.
ART = {"soft_temperature": 0.3, "soft_iters": 40, "sample_multiplier": 10, "min_side_fraction": 0.05, "min_side_points": 1,
       "soft_coordinates": "raw", "moment_directions": False}  # fmt: skip
# MPI ranks per case by dimension, one CPU thread each; the engine's work stealing spreads the tree's nodes over
# them. The rank count sets the build time, not the tree (the same queries and leaves on 1 to 64 ranks at d = 3, 5
# and 10). On a loaded Grace node the 5-D tol 0.1 case built fastest on 16 ranks (4.4x one rank, slower from 32 on),
# and the 10-D tol 0.5 case on 32 (1.9x 16 ranks, slower on 64).
RANKS = {"rosenbrock": {2: 16, 3: 16, 5: 16, 10: 32}, "gaussian_mixture": {2: 16, 3: 16, 5: 16, 10: 16}}


@dataclass(frozen=True)
class Case:
    """One ART training run and its predictions; ``tol`` is the relative tolerance (no absolute one)."""

    function: str
    d: int
    tol: float
    seed: int
    method: str = "art_quadratic"
    ranks: int = 1
    experiments: tuple[str, ...] = field(default=(), compare=False)

    atol = None  # the runner's contract: no absolute tolerance

    @property
    def key(self) -> str:
        """A file-name-safe identity from the settings alone (experiments excluded)."""
        return f"{self.function}_d{self.d}_tol{self.tol:g}_{self.method}_s{self.seed}_r{self.ranks}"

    @property
    def series(self) -> tuple:
        """The cases that differ only in tolerance (and seed): the runner projects costs along one."""
        return (self.function, self.d, self.method)

    def as_dict(self) -> dict:
        return {**asdict(self), "key": self.key}


def cases() -> list[Case]:
    """Every case of the study, each once, with the experiments it serves (a run two experiments share is one case)."""
    out = []
    for name, fn in FUNCTIONS.items():
        for d in fn.dims:
            for tol in fn.tolerances:
                tags = ("dimension", "convergence") if d == CONVERGENCE_D else ("dimension",)
                out += [Case(name, d, tol, s, "art_quadratic", RANKS[name][d], experiments=tags) for s in SEEDS]
                out += [Case(name, d, tol, s, m, 1, experiments=(*tags, "device")) for s in SEEDS for m in DEVICE_METHODS]
    for name, blocks in ORDER.items():
        out += [Case(name, d, tol, s, m, 1, experiments=("order",))
                for dims, tolerances in blocks for d in dims for tol in tolerances for s in SEEDS for m in DEVICE_METHODS]  # fmt: skip
    for name, (dims, tolerances, methods) in STRUCTURE.items():
        out += [Case(name, d, tol, s, method, 1, experiments=("structure",))
                for d in dims for tol in tolerances for s in SEEDS for method in methods]  # fmt: skip
    for name, dims in STRUCTURE_HIGH_D.items():
        out += [Case(name, d, tol, s, "art_quadratic_both", 1, experiments=("structure",))
                for d in dims for tol in STRUCTURE[name][1] for s in SEEDS]  # fmt: skip
    merged: dict[str, Case] = {}
    for c in out:
        seen = merged.get(c.key)
        merged[c.key] = c if seen is None else replace(seen, experiments=(*seen.experiments, *c.experiments))
    return list(merged.values())


def cost_order(case: Case) -> tuple:
    """Seed 0 of everything first (it calibrates the projected cost of the other seeds), then small d and loose tolerances."""
    return (case.seed != 0, case.seed, case.d, -math.log(case.tol), case.function, case.method)
