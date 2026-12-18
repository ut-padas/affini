"""
The ART paper's study as data: every experiment's cases, from which the runner's order and the tables
follow. A setting is changed here and nowhere else.

Experiment 2 (convergence): ART with quadratic leaves and no kernel, on Rosenbrock shifted so its
minimum is 1, at d = 2, 3, 5, 10 and relative tolerances 0.5, 0.2, 0.1, and on src.problems' rotated
Gaussian mixture on [-1, 1]^d at tolerances 0.1, 0.05, 0.02. The 5-D cases at each function's three
tolerances are the convergence table; every case is in the dimension table, one column per tolerance.
Training stops a node when every point passes |f - f_hat| / |f| < tol (pointwise, rtol only: f >= 1,
so no floor is needed), and the tree starts from one box root with no initial sample, which queries
its own n = ceil(m p) points. Every case is built on RANKS[function][d] MPI ranks with one CPU thread
each.
"""

import math
from dataclasses import asdict, dataclass, field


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
    # stays within [1, 3], so a relative tolerance of 0.5 is met by one quadratic leaf: its tolerances are tighter.
    "gaussian_mixture": Function("Gaussian mixture", (-1.0, 1.0), 1.0, (2, 3, 5, 10), (0.1, 0.05, 0.02)),
}
# Each function is shifted so its minimum is 1: a relative test |e| / |f| < tol then never divides by
# a value near zero, and needs no absolute floor.
SHIFTED_MINIMUM = 1.0
SEEDS = (0, 1)
CONVERGENCE_D = 5
# Uniform test points per dimension, drawn from TEST_SEED and the (function, d) pair, never from a run's seed.
TEST_POINTS_PER_D = 10_000
TEST_SEED = 20_261_218
# The ART methods by name: the leaf model of each. Experiment 2 uses quadratic leaves.
METHODS = {"art_quadratic": "quadratic_lsq"}
ERROR_METRIC = "pointwise"
MAX_LEVELS = 50
# ARTSettings fields the study sets; every other field keeps the library's default.
ART = {"soft_temperature": 0.3, "soft_iters": 40, "sample_multiplier": 10, "min_side_fraction": 0.05, "min_side_points": 1}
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
    """Every case of the study, each once, with the experiments it serves."""
    out = []
    for method in METHODS:
        for name, fn in FUNCTIONS.items():
            for d in fn.dims:
                for tol in fn.tolerances:
                    tags = ("dimension", "convergence") if d == CONVERGENCE_D else ("dimension",)
                    out += [Case(name, d, tol, s, method, RANKS[name][d], experiments=tags) for s in SEEDS]
    return out


def cost_order(case: Case) -> tuple:
    """Seed 0 of everything first (it calibrates the projected cost of the other seeds), then small d and loose tolerances."""
    return (case.seed != 0, case.seed, case.d, -math.log(case.tol), case.function, case.method)
