"""
Settings for adaptive clustering, and the components they select.

``TrainingConfig`` holds every algorithm setting. The pieces of the refinement
loop that can be swapped are *components*:

=================  ================================  ===================================
component          base class / registry             default
=================  ================================  ===================================
local_model        ``LocalModel`` / LOCAL_MODELS      from ``mode`` (and ``store_hess``)
split_strategy     ``SplitStrategy`` / SPLIT_STRATEGIES  from ``mode``
sampler            ``Sampler`` / SAMPLERS             ``sampling_method``
acceptance         ``AcceptanceCriterion`` / ACCEPTANCE_CRITERIA  ``error_metric``, atol, rtol
trust_region       ``TrustRegion`` / TRUST_REGIONS    ``CovarianceEllipsoid(q_reg)``
=================  ================================  ===================================

Each component field accepts an instance, a registered name, or ``(name,
settings)`` (see ``src.components.registry``); ``None`` uses the default. A ``SurrogateMode``
is therefore only a preset pair (local model, split strategy). Components built
by name receive the matching configuration values (``min_pts_per_cluster``,
``atol``/``rtol``, ``q_reg``) when their constructor accepts them.

``components()`` resolves the components once per configuration; the data the
loop must provide (gradients at every point or at the centroids, an exact
Hessian) follows from the resolved local model and split strategy together.
Under MPI every rank builds its own configuration, so every rank must be given
the same component specs.

``algorithm`` selects one of two algorithm plans over the same refinement engine
(``src.engine``): ``"afinni"`` (the default, AFINNI's adaptive clustering) or ``"art"``, ART's adaptive regression tree (``src.art``; settings in
``ARTSettings``), which needs an explicit ``domain``.
"""

import dataclasses
import logging
import math
import numbers
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.components.acceptance import (
    ACCEPTANCE_CRITERIA,
    AcceptanceCriterion,
    Tolerance,
    normalize_tolerance,
)
from src.components.local_models import LOCAL_MODELS, LocalModel, local_model_for_mode
from src.components.modes import SurrogateMode
from src.components.registry import ComponentSpec, component_spec
from src.components.sampling import SAMPLERS, Sampler
from src.components.splitting import (
    SPLIT_STRATEGIES,
    SplitStrategy,
    split_strategy_for_mode,
)
from src.components.trust_regions import TRUST_REGIONS, CovarianceEllipsoid, TrustRegion

logger = logging.getLogger(__name__)

# ART's defaults that depend on its leaf model: the ``ARTSettings`` fields left None take one of these two
# sets (``ARTSettings.resolved``), which name the same fields.
#
# Affine leaves, and any other leaf model that is not quadratic. A node has few coefficients (d + 1), so many
# points per coefficient and a long search are affordable, and they pay: with the quadratic set below, affine
# leaves cost several times more at equal error on Rosenbrock at d = 10.
AFFINE_ART_DEFAULTS = {
    "sample_multiplier": 50.0,
    "min_node_points": 0,
    "soft_iters": 200,
    "soft_temperature": 0.1,
    "soft_coordinates": "whitened",
    "moment_directions": False,
}
# Quadratic leaves. A node has (d + 1)(d + 2)/2 coefficients, so its points dominate the evaluations: at equal
# relative L2 error, m = 10 needed 0.14 to 0.64 times the evaluations of m = 50 on every problem measured.
# In few dimensions 10 p is a small sample (60 points at d = 2, 150 at d = 4), and a leaf can pass its test
# while it misses a feature: n points independent of a leaf that all pass exclude, at 95% confidence, only failing fractions
# of the node above about 3 / n. The points of a node are also its fit's, so for them this is a guide, not a bound. The
# minimum of 200 (1.5%) sets n up to d = 4; from d = 5, 10 p is larger.
QUADRATIC_ART_DEFAULTS = {
    "sample_multiplier": 10.0,
    "min_node_points": 200,
    "soft_iters": 40,
    "soft_temperature": 0.3,
    "soft_coordinates": "whitened",
    "moment_directions": True,
}


@dataclass(frozen=True)
class Components:
    """The resolved components of one configuration."""

    local_model: LocalModel
    split_strategy: SplitStrategy
    sampler: Sampler
    acceptance: AcceptanceCriterion
    trust_region: TrustRegion

    def describe(self) -> dict[str, dict[str, Any]]:
        """``{component: {"name": ..., "settings": ...}}``, e.g. for saving with a model."""
        return {f.name: component_spec(getattr(self, f.name)) for f in dataclasses.fields(self)}


@dataclass(kw_only=True)
class ARTSettings:
    """
    Settings of ``algorithm="art"`` (see ``src.art``).

    Every node is topped up to ``max(ceil(sample_multiplier * p), min_node_points)`` training points
    before it is fitted (``n`` in the companion, ``m`` the ``sample_multiplier``), with ``p`` the
    leaf model's coefficients per output, ``d + 1`` for an affine leaf (``ARTPlan.n_coefficients``;
    the reference ART's ``n_node``, and its multiplier is 50). New
    points are uniform in a box or grid root and hit-and-run endpoints (``walk_steps``
    steps from a random inherited point) elsewhere. Each side must inherit at least
    ``max(min_side_points, ceil(min_side_fraction * n))`` of the n rows being split.
    Binned initialization also requires p rows per side for the hard fits.

    ``sample_multiplier``, ``min_node_points``, ``soft_iters``, ``soft_temperature``, ``soft_coordinates``
    and ``moment_directions`` are None until given: their defaults are ``AFFINE_ART_DEFAULTS`` or
    ``QUADRATIC_ART_DEFAULTS`` by the leaf model, adjusted to ``split_search``, and
    ``TrainingConfig.resolved_art()`` returns the settings a run uses. The tolerance bounds the error
    at a node's training points only, so a smaller ``sample_multiplier`` gives larger errors between
    them at the same tolerance; compare settings at equal error, not at equal tolerance.
    """

    # "grid": num_initial_clusters cells over the domain; "voronoi": the Voronoi cells of
    # the initial clustering's centres (initial_clustering_method), clipped to the domain.
    roots: Literal["box", "grid", "voronoi"] = "box"
    # "hit_and_run": top every node up inside its polytope before fitting (ART's budget).
    # "convex_combination": AFINNI's convex-combination augmentation of rejected nodes,
    # so one tree can be compared under both predictors (kNN and routing).
    sampling: Literal["hit_and_run", "convex_combination"] = "hit_and_run"
    sample_multiplier: float | None = None  # m in the companion; None: 10 for quadratic leaves, else 50
    # The fewest training points of a node, whatever m p is. None: 200 for quadratic leaves whose
    # sample_multiplier is not given, else 0, so a given sample_multiplier sets the node's size alone.
    min_node_points: int | None = None
    # Fresh points per node on which the deployed model is checked before acceptance; a
    # diagnostic, not a certificate (the global claim is AdaptiveSurrogate.audit). 0: none.
    validation_samples: int = 0
    min_side_points: int = 1
    min_side_fraction: float = 0.05
    walk_steps: int = 20  # hit-and-run steps per chain, tau in the companion
    # Chains whose endpoints still drift between the halfway and last step (standardized
    # mean difference > mixing_z) are continued, doubling, up to max_walk_steps (default
    # 4 * walk_steps); nodes that still drift get validation_status "insufficient_sampling".
    max_walk_steps: int | None = None
    mixing_z: float = 4.0
    # How a rejected node's plane is chosen: "gap" (the split strategy's direction,
    # cut near the median), "bins" (up to min(n_bins, n // p) bins along n_directions
    # directions, the n_screened best cuts re-checked directly) or "soft" (start at
    # the best binned cut and retain the last feasible accepted optimizer iterate).
    split_search: Literal["gap", "bins", "soft"] = "soft"
    n_bins: int = 16
    n_directions: int = 6
    n_screened: int = 3
    # From this many leaf coefficients p, the bins search ranks its cuts and the soft search
    # optimizes its plane with proxy fits ([v, 1, ((u - mean)^T w)^2 / w^T C w] on the node's whitened
    # points v, C its covariance: d + 2 coefficients, the last the squared distance to the plane w
    # being judged, in units of the node's spread across it, so no feature shrinks with the node
    # below the fixed ridge) instead of the leaf model's, so a quadratic leaf's p^3 work per fitted
    # system becomes (d + 2)^3 (231 -> 22 at d = 20). The proxy fits the
    # residual of the node's own leaf fit, not f, which would spend its cuts on curvature the leaves
    # fit exactly; the plane feature lets it see curvature across the plane, which that residual
    # keeps when the leaves need a cut. The residual's energy direction joins the direction bank,
    # the leaf model's hard SSE judges the best cut of each of the n_screened best directions, and
    # the soft search keeps only planes with p rows per side, which the leaf model judges again
    # and replaces by the bins search's plane when worse. Below about 100 coefficients the saving
    # is small. None: always the leaf model's fits.
    affine_search_from: int | None = 100
    # None: 40 for quadratic leaves, else 200. With affine leaves, against 40, on the reference ART's
    # benchmark problems at d >= 3, 200 iterations build 5-30%
    # fewer leaves for the same test error (4x fewer on a 5-D plane wave), and so fewer oracle
    # calls, for about 2-3x the training time where the trees are about the same size. The
    # reference's presets use 20 (with sample_multiplier 10); scripts/art_comparison.py passes its
    # --max-iters, so a comparison runs both at the same cap.
    soft_iters: int | None = None
    # The soft gate's width (h in the companion) is soft_temperature times a per-node length, held
    # fixed through the node's soft search. "std": the std of the node's scores along the bins
    # search's plane, its thickness across the plane, the same unit in every dimension.
    # "median_nn": the median distance from a point to its nearest neighbour among the node's first
    # SOFT_NN_POINTS points, the reference ART's rule (c times it; c = 1 in its presets); it grows
    # with d relative to the std. On a cube domain the scaling to u leaves both rules' gates equal to
    # the reference's. "median_nn" runs on the CPU only. None: 0.3 for quadratic leaves, else 0.1.
    soft_temperature: float | None = None
    soft_temperature_scale: Literal["std", "median_nn"] = "std"
    soft_weight_floor: float = 1e-8  # delta in W = delta + (1 - 2 delta) sigma
    # The coordinates the soft search's gate moves in (split_search="soft" only). "raw": the normalized
    # points u. "whitened": each node's centred, whitened points v = Lambda^-1/2 E^T (u - mean), with
    # E Lambda E^T the node's covariance; the found plane is mapped back to u. The fits keep their u
    # features (an affine change of coordinates spans the same polynomials) and the bins search is
    # unaffected, but gradient descent on the plane is not invariant to the coordinates: whitening
    # preconditions it, and makes the "std" gate width soft_temperature in every direction.
    # None: "whitened" for the soft search.
    soft_coordinates: Literal["raw", "whitened"] | None = None
    # Add two moment directions of each node to the bins search's n_directions candidates, both
    # from the node's whitened points v and its affine fit. The slope: the fit's slope mapped back
    # to u, C^-1 cov(u, y) with C the node's covariance (the average gradient), of the output whose
    # fit explains the most tolerance-scaled variance. The residual principal Hessian direction
    # (Li 1992, Cook 1998): the eigenvector of largest |eigenvalue| of (1/n) sum_i r_i v_i v_i^T,
    # r the fit's residual (over the outputs, the largest |eigenvalue| of any output's matrix).
    # The pHd direction finds curvature the affine fit misses, such as the normal of a crease, and
    # the slope finds where the output rises fastest, where the curvature estimates (the metric's
    # eigenvectors and pHd) see little: at an inflection of a curved ridge the ridge bends no more
    # than a weak bowl across it, and only the slope points along the ridge's profile.
    # None: on for quadratic leaves whose split_search has a direction bank ("bins" or "soft").
    moment_directions: bool | None = None
    # How every ART fit solves its least squares: "lstsq", as the reference ART does (no ridge;
    # Cholesky of the normal equations where their reciprocal condition is >= 1e-10, else QR
    # on the node's rows, then SVD; split-search fits without a ridge too), or "tikhonov",
    # AFINNI's fit with its ridge (1e-8 tr(Sigma) for affine leaves, 1e-10 of the mean diagonal
    # for quadratic ones, 1e-8 of the mean diagonal in the split search), which biases a thin
    # node's slope by about 1e-8 * aspect^2.
    leaf_fit: Literal["lstsq", "tikhonov"] = "lstsq"
    # Store the trust matrix per leaf (T in the companion; needed only by predictor="knn";
    # d^2 per leaf).
    store_trust_matrix: bool = True
    # Work-stealing threshold and grant size in queued points (w_* and w_s in the companion);
    # None: a few nodes' worth (src.art).
    steal_min_load: int | None = None
    steal_size: int | None = None

    def __post_init__(self) -> None:
        """
        Validate the settings, and hold every integer as a Python int: a NumPy unsigned one would
        turn the int64 counts it meets into floats.
        """
        for name in (f.name for f in dataclasses.fields(self)):
            value = getattr(self, name)
            if isinstance(value, numbers.Integral) and not isinstance(value, bool):
                setattr(self, name, int(value))
        for name, choices in (
            ("roots", ("box", "grid", "voronoi")),
            ("sampling", ("hit_and_run", "convex_combination")),
            ("split_search", ("gap", "bins", "soft")),
            ("leaf_fit", ("lstsq", "tikhonov")),
            ("soft_temperature_scale", ("std", "median_nn")),
            ("soft_coordinates", ("raw", "whitened")),
        ):
            if getattr(self, name) not in choices and not (name == "soft_coordinates" and self.soft_coordinates is None):
                raise ValueError(f"ARTSettings.{name} must be one of {choices}; got {getattr(self, name)!r}.")
        if self.soft_coordinates == "whitened" and self.split_search != "soft":
            raise ValueError("soft_coordinates='whitened' needs split_search='soft'.")
        if self.moment_directions is not None and not isinstance(self.moment_directions, bool):
            raise ValueError(f"moment_directions must be a bool; got {self.moment_directions!r}.")
        if self.moment_directions and self.split_search == "gap":
            raise ValueError("moment_directions needs split_search='bins' or 'soft' (a direction bank).")
        if self.sampling == "convex_combination" and self.validation_samples:
            raise ValueError("validation_samples needs sampling='hit_and_run' (fresh points inside each node).")
        if self.affine_search_from is not None and (
            not isinstance(self.affine_search_from, numbers.Integral) or self.affine_search_from < 1
        ):
            raise ValueError(f"affine_search_from must be None or an integer >= 1; got {self.affine_search_from!r}.")
        for name, low in (("n_bins", 2), ("n_directions", 1), ("n_screened", 1), ("soft_iters", 0)):
            value = getattr(self, name)
            if name == "soft_iters" and value is None:
                continue
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}; got {value!r}.")
        if (self.soft_temperature is not None and not self.soft_temperature > 0) or not (0 <= self.soft_weight_floor < 0.5):
            raise ValueError("soft_temperature must be > 0 and soft_weight_floor in [0, 0.5).")
        if self.sample_multiplier is not None and not (
            isinstance(self.sample_multiplier, numbers.Real) and self.sample_multiplier > 0
        ):
            raise ValueError(f"sample_multiplier must be > 0; got {self.sample_multiplier!r}.")
        if self.min_node_points is not None and (
            not isinstance(self.min_node_points, numbers.Integral) or isinstance(self.min_node_points, bool) or self.min_node_points < 0
        ):
            raise ValueError(f"min_node_points must be None or an integer >= 0; got {self.min_node_points!r}.")
        if not isinstance(self.min_side_fraction, numbers.Real) or not 0 <= self.min_side_fraction < 0.5:
            raise ValueError("min_side_fraction must be in [0, 0.5).")
        for name, low in (("validation_samples", 0), ("min_side_points", 1), ("walk_steps", 1)):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}; got {value!r}.")
        if self.max_walk_steps is not None and (
            not isinstance(self.max_walk_steps, numbers.Integral) or self.max_walk_steps < self.walk_steps
        ):
            raise ValueError(f"max_walk_steps must be None or an integer >= walk_steps; got {self.max_walk_steps!r}.")
        if not self.mixing_z > 0:
            raise ValueError(f"mixing_z must be > 0; got {self.mixing_z!r}.")
        for name in ("steal_min_load", "steal_size"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, numbers.Integral) or value < 1):
                raise ValueError(f"{name} must be None or an integer >= 1; got {value!r}.")

    def resolved(self, local_model: str) -> "ARTSettings":
        """A copy with every leaf-dependent default filled in for leaves of the registered model ``local_model``."""
        defaults = dict(QUADRATIC_ART_DEFAULTS if local_model == "quadratic_lsq" else AFFINE_ART_DEFAULTS)
        if self.split_search != "soft":  # no soft search to move a plane in whitened coordinates
            defaults["soft_coordinates"] = "raw"
        if self.split_search == "gap":  # no direction bank to add the moment directions to
            defaults["moment_directions"] = False
        if self.sample_multiplier is not None:  # the caller chose the node's size
            defaults["min_node_points"] = 0
        return dataclasses.replace(self, **{k: v for k, v in defaults.items() if getattr(self, k) is None})


@dataclass(kw_only=True)
class TrainingConfig:
    """
    Every algorithm setting of a training run (``AdaptiveSurrogate.train`` or
    ``refine``); the functions to evaluate go in an ``Evaluator``.
    All fields are keyword-only and only a tolerance (or an ``acceptance`` that
    brings its own) is required.
    """

    # --- Surrogate and acceptance test ---
    mode: SurrogateMode = SurrogateMode.AFFINE_COV_HESS
    # Error tolerances for accepting a cluster (alpha_tol and r_tol in the companion): a
    # scalar, one value per output component, or None (that test never accepts). At least
    # one is required unless ``acceptance`` brings its own; see src.components.acceptance.
    atol: Tolerance = None
    rtol: Tolerance = None
    error_metric: Literal["L2", "Linf", "pointwise"] = "Linf"

    # --- Initial clustering ---
    initial_clustering_method: Literal["kmeans", "knndbscan", "uniform_grid"] = "kmeans"
    num_initial_clusters: int = 100  # N_init in the companion

    # --- Refinement ---
    # N_min in the companion: a rejected cluster is augmented to at least 2 * N_min points.
    min_pts_per_cluster: int = 100
    sampling_method: str = "convex_combination"  # see src.components.sampling.SAMPLERS
    # Floor on the eigenvalues of each cluster's scatter matrix (unnormalized, so q_reg / n on
    # the covariance) before it is inverted into the trust matrix (gamma and T in the companion).
    q_reg: float = 1e-6
    # Deepest level fitted: depths 0 to max_levels are fitted (max_levels + 1 levels); clusters
    # still unresolved there leave their points without a leaf and the run reports converged=False.
    max_levels: int = 50
    batch_size: int = 10_000_000  # max points moved to the device per batch
    seed: int = 0
    max_clusters_est: int = 1_000_000  # initial capacity of the output buffers (all ranks), capped by bytes; they grow on demand
    use_work_stealing: bool = True

    # --- Outputs ---
    # Store a Hessian per accepted cluster and use it in a second-order Taylor
    # prediction. Only TAYLOR_LSQ_HESS estimates one; elsewhere it is ignored.
    store_hess: bool = False
    # Deprecated and ignored: what is stored is decided by the local model (affine
    # modes always store A_fit/b_fit). Kept so existing callers still work.
    store_affine_fits: bool = False

    # --- Algorithm plan (see the module docstring) ---
    algorithm: Literal["afinni", "art"] = "afinni"
    # ART only: ((lower_1, ..., lower_d), (upper_1, ..., upper_d)), or
    # "data_bbox" to use the bounding box of the training points (recorded as such).
    domain: Any = None
    art: ARTSettings | dict | None = None  # None: ARTSettings() when algorithm='art'

    # --- Diagnostics (see src.infra.profiling) ---
    log_mem_stats: bool = False
    profile_timing: bool = False  # per-phase time totals (synchronizes the GPU)
    profile_events: bool = False  # also record a timeline of phases, steals and loads
    profile_dir: str | Path | None = None  # also stream events to <dir>/rank_<r>.jsonl; stored as str
    save_all_gen_training_data: bool = False

    # --- Components (None: the default for mode / the settings above) ---
    local_model: ComponentSpec = None
    split_strategy: ComponentSpec = None
    sampler: ComponentSpec = None
    acceptance: ComponentSpec = None
    trust_region: ComponentSpec = None

    _components: Components | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate settings early, normalize the tolerances and profile_dir, warn about save_all_gen_training_data, and drop ``store_hess`` where no model can use it."""
        self.mode = SurrogateMode(self.mode)
        if self.algorithm not in ("afinni", "art"):
            raise ValueError(f"algorithm must be 'afinni' or 'art'; got {self.algorithm!r}.")
        if isinstance(self.art, dict):
            self.art = ARTSettings(**self.art)
        if self.algorithm == "art":
            self.art = self.art or ARTSettings()
            self.domain = _normalize_domain(self.domain)
        elif self.domain is not None or self.art is not None:
            raise ValueError("domain and art only apply to algorithm='art'.")
        if self.profile_dir is not None:
            self.profile_dir = str(self.profile_dir)
        # Normalized to a float or a tuple so to_dict() stays serializable.
        self.atol = normalize_tolerance("atol", self.atol)
        self.rtol = normalize_tolerance("rtol", self.rtol)
        # An instance or (name, settings) acceptance carries its own tolerances.
        if self.atol is None and self.rtol is None and (self.acceptance is None or isinstance(self.acceptance, str)):
            raise ValueError("Give atol, rtol or both: an acceptance test needs a tolerance.")
        if not (isinstance(self.q_reg, numbers.Real) and math.isfinite(self.q_reg) and self.q_reg >= 0):
            raise ValueError(f"q_reg must be a finite number >= 0; got {self.q_reg!r}.")
        for name, low in (
            ("num_initial_clusters", 1),
            ("min_pts_per_cluster", 1),
            ("batch_size", 1),
            ("max_levels", 0),
            ("max_clusters_est", 1),
        ):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}; got {value!r}.")
        if self.sampler is None and self.sampling_method not in SAMPLERS:
            raise ValueError(
                f"Unknown sampling method {self.sampling_method!r}; "
                f"choose one of {sorted(SAMPLERS)}."
            )
        if self.acceptance is None and self.error_metric not in ACCEPTANCE_CRITERIA:
            raise ValueError(
                f"Unknown error metric {self.error_metric!r}; "
                f"choose one of {sorted(ACCEPTANCE_CRITERIA)}."
            )
        if self.store_hess and self.local_model is not None:
            self.store_hess = False
            logger.warning(
                "store_hess is ignored when local_model is given; configure the model "
                "instead (e.g. TaylorModel(second_order=True))."
            )
        elif self.store_hess and self.mode != SurrogateMode.TAYLOR_LSQ_HESS:
            self.store_hess = False
            logger.warning(
                f"store_hess is only supported by {SurrogateMode.TAYLOR_LSQ_HESS.value}; "
                f"ignoring it for mode {self.mode.value}."
            )
        if self.save_all_gen_training_data:
            warnings.warn(
                "save_all_gen_training_data writes one file per batch into ./saved_training_data/, "
                "then rank 0 stacks the points (X only, no f values) into ./<name>.npy and deletes "
                "the whole folder, including files of any other run using it. Run one such job per "
                "working directory, on a filesystem every MPI rank shares; runs with the same "
                "tolerances and dimension overwrite each other's output.",
                UserWarning,
                stacklevel=3,
            )

    def _local_model(self) -> LocalModel:
        """The configured local model; an ART run's least-squares leaves solve as ``art.leaf_fit`` says."""
        model = (local_model_for_mode(self.mode, second_order=self.store_hess) if self.local_model is None
                 else LOCAL_MODELS.create(self.local_model))  # fmt: skip
        if self.algorithm == "art" and hasattr(model, "fit_method"):
            model = LOCAL_MODELS.create((model.name, {**model.settings(), "fit": self.art.leaf_fit}))
        return model

    def resolved_art(self) -> ARTSettings | None:
        """
        The ART settings this run uses, the defaults of its leaf model filled in; None for AFINNI. ``art``
        itself keeps what the caller gave, so a ``dataclasses.replace`` with another leaf model takes that
        model's defaults.
        """
        return None if self.art is None else self.art.resolved(self.components().local_model.name)

    def components(self) -> Components:
        """The local model, split strategy, sampler, acceptance criterion and trust region."""
        if self._components is None:
            self._components = Components(
                local_model=self._local_model(),
                split_strategy=(
                    split_strategy_for_mode(self.mode, self.min_pts_per_cluster)
                    if self.split_strategy is None
                    else SPLIT_STRATEGIES.create(
                        self.split_strategy, min_pts_per_cluster=self.min_pts_per_cluster
                    )
                ),
                sampler=SAMPLERS.create(
                    self.sampling_method if self.sampler is None else self.sampler
                ),
                acceptance=ACCEPTANCE_CRITERIA.create(
                    self.error_metric if self.acceptance is None else self.acceptance,
                    atol=self.atol,
                    rtol=self.rtol,
                ),
                trust_region=(
                    CovarianceEllipsoid(self.q_reg)
                    if self.trust_region is None
                    else TRUST_REGIONS.create(self.trust_region, q_reg=self.q_reg)
                ),
            )
        return self._components

    # Which data the loop must provide follows from the local model and the split
    # strategy together (their needs_* flags), so a new mode or component only has
    # to declare those.

    @property
    def requires_f_centroids(self) -> bool:
        """True if some component reads f at the centroids (AFINNI always evaluates it)."""
        c = self.components()
        return bool(c.local_model.needs_centroid_value or c.split_strategy.needs_centroid_value)

    @property
    def requires_grad_everywhere(self) -> bool:
        """True if gradients must be evaluated (and carried) at every point."""
        c = self.components()
        return bool(c.split_strategy.needs_point_grad or c.local_model.needs_point_grad)

    @property
    def requires_grad_centroids(self) -> bool:
        """True if gradients must be evaluated at the cluster centroids."""
        c = self.components()
        return bool(c.local_model.needs_centroid_grad or c.split_strategy.needs_centroid_grad)

    @property
    def requires_no_grads(self) -> bool:
        """True if the configuration needs no gradients at all."""
        return not (self.requires_grad_everywhere or self.requires_grad_centroids)

    @property
    def requires_hessian_fn(self) -> bool:
        """True if an exact Hessian function must be provided."""
        return bool(self.components().split_strategy.needs_hessian_fn)

    def to_dict(self) -> dict[str, Any]:
        """The settings and resolved components as plain, serializable values."""
        out = {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.init and f.name not in Components.__dataclass_fields__
        }
        out["mode"] = self.mode.value
        out["art"] = dataclasses.asdict(self.resolved_art()) if self.art is not None else None
        out["components"] = self.components().describe()
        return out

    def generated_data_name(self, d: int) -> str:
        """File prefix for ``save_all_gen_training_data``; a per-component tolerance is joined with '-'."""
        tags = [
            "none" if t is None else "-".join(f"{v:g}" for v in (t if isinstance(t, tuple) else (t,)))
            for t in (self.atol, self.rtol)
        ]
        return f"train_data_atol_{tags[0]}_rtol_{tags[1]}_d{d}"


def _normalize_domain(domain: Any) -> str | tuple[tuple[float, ...], tuple[float, ...]]:
    """``"data_bbox"`` or validated ``(lower, upper)`` float tuples with ``lower < upper``."""
    if isinstance(domain, str):
        if domain != "data_bbox":
            raise ValueError(f"domain must be (lower, upper) or 'data_bbox'; got {domain!r}.")
        return domain
    if domain is None:
        raise ValueError(
            "algorithm='art' needs domain=(lower, upper) bounds, or domain='data_bbox' to "
            "use the training points' bounding box: the domain is what routing covers and "
            "what AdaptiveSurrogate.audit samples, so it is never inferred silently."
        )
    import numpy as np

    bounds = np.asarray(domain, dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[0] != 2 or not np.all(np.isfinite(bounds)) or not np.all(bounds[0] < bounds[1]):
        raise ValueError(f"domain must be finite (lower, upper) vectors with lower < upper; got {domain!r}.")
    return tuple(map(float, bounds[0])), tuple(map(float, bounds[1]))


# --- Size heuristics (used by the examples and the launcher) ---------------------


def default_n_train(dim: int, *, base: float = 1.3, factor: int = 50_000) -> int:
    """Training points for a ``dim``-dimensional problem: ``factor * base**dim``."""
    return int(factor * base**dim)


def default_num_initial_clusters(dim: int, *, base: float = 1.3, factor: int = 25) -> int:
    """``num_initial_clusters`` for a ``dim``-dimensional problem: ``factor * base**dim``."""
    return int(factor * base**dim)


def default_min_pts_per_cluster(dim: int, *, base: float = 1.3, factor: int = 100) -> int:
    """``min_pts_per_cluster`` for a ``dim``-dimensional problem: ``factor * base**dim``."""
    return int(factor * base**dim)
