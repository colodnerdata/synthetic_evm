"""Configuration and scenario assumptions for the synthetic EVM generator.

This module contains *assumptions*, not simulation mechanics. Keeping scenario
settings here makes it easy to tune the portfolio without touching the code
that converts those assumptions into PV/EV/AC.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Tuple


# Default project shape: one $100M project, 60 months, 10 WBS elements. These
# are the defaults of ``generate_portfolio`` and are not scenario-specific.
DEFAULT_TOTAL_BAC = 100_000_000.0
DEFAULT_PLAN_MONTHS = 60
DEFAULT_N_WBS = 10

# How project BAC is split across WBS elements (see ``engine.partition_bac``).
# ``generate_portfolio`` cycles through these in order by project, so a default
# eight-scenario portfolio exercises each one twice.
PARTITION_METHODS = ("balanced", "moderate", "concentrated", "dominant_wbs")

# Shape of a WP's planned resource consumption over its duration (see
# ``engine._spread_weights``). Chosen uniformly at random per WP.
SPREAD_PROFILES = ("uniform", "front_loaded", "back_loaded", "middle_peak", "two_peak")

# Planned WP duration distribution, in months. It is centered around roughly
# seven months (mean about 6.9), with a small population of short WPs retained
# so 0/100 and 50/50 techniques still occur occasionally. Longer WPs naturally
# fall to weighted-milestone, percent-complete, or LOE EVTs.
#
# WP_DURATION_PROBS pairs element-for-element with WP_DURATION_MONTHS and must
# have the same length; the engine normalizes it, but keep it summing to 1.0.
WP_DURATION_MONTHS = tuple(range(1, 13))
WP_DURATION_PROBS = (
    0.01,  # 1 month
    0.02,  # 2 months
    0.04,  # 3 months
    0.08,  # 4 months
    0.12,  # 5 months
    0.17,  # 6 months
    0.17,  # 7 months
    0.14,  # 8 months
    0.10,  # 9 months
    0.07,  # 10 months
    0.05,  # 11 months
    0.03,  # 12 months
)

# Shape parameters used to create right-tailed schedule slippage. Beta(a, b)
# with a < b puts most observations near the low end while preserving a thinner
# but materially longer right tail. The resulting g(t) population therefore has
# lots of modest deviations and occasional ugly ones rather than uniform delay.
#
# Each draw is ``low + g_tail_scale * span * Beta(a, b)`` (see
# ``engine._right_tail_draw``), in units of planned WP duration: 0.25 means a
# quarter of the planned length. ``low`` is the minimum effect, ``span`` the
# width of the beta's range at ``g_tail_scale = 1``. The engine also caps each
# kind (``minor_delay`` 0.75, ``slow_slip`` and ``recover_early_slip`` 1.00,
# ``stall_length`` 0.90) so a heavy tail cannot produce an absurd WP.
G_RIGHT_TAIL = {
    "minor_delay": {"low": 0.04, "span": 0.46, "a": 1.25, "b": 3.20},
    "slow_slip": {"low": 0.08, "span": 0.70, "a": 1.25, "b": 2.80},
    "recover_early_slip": {"low": 0.10, "span": 0.70, "a": 1.30, "b": 2.80},
    "stall_length": {"low": 0.08, "span": 0.55, "a": 1.20, "b": 2.60},
}

# Latent WBS schedule-logic archetypes. These do not appear in the public output.
# A relationship is simple zero-lag Finish-to-Start (FS): a successor cannot
# begin actual technical progress until its predecessor has actually completed.
#
# ``parallel`` has no explicit WP logic.
# ``mixed_fs`` links a moderate share of eligible WPs.
# ``fs_heavy`` links most WPs for which a sensible planned predecessor exists.
WBS_LOGIC_PROFILES = {
    "parallel": {"weight": 0.35, "link_probability": 0.00},
    "mixed_fs": {"weight": 0.45, "link_probability": 0.50},
    "fs_heavy": {"weight": 0.20, "link_probability": 0.85},
}


@dataclass(frozen=True)
class ScenarioConfig:
    """Parameters controlling schedule and cost behavior for one scenario.

    g_probs
        Probability weights for WP-level actual-progress time warps. Keys must
        be exactly the six kinds ``on_time``, ``minor_delay``, ``slow``,
        ``ahead``, ``recover`` and ``stall`` (see ``engine._choose_g_profile``);
        values are normalized, so they need not sum to 1.
    g_tail_scale
        Multiplier on right-tail schedule-slippage magnitude. Values above 1
        make delay/stall tails more severe without changing the scenario's
        categorical mix of g(t) types.
    cost_mean / cost_sd
        Distribution of persistent WP cost efficiency. A factor above 1.0
        means the same underlying work consumes more actual cost than budget.
    shock_events / shock_range
        Sparse project-wide temporary cost pressure, e.g. overtime or supplier
        price effects. ``shock_events`` is the Poisson mean event count.
    drift_mean / drift_sd
        Gradual project-wide cost-factor drift over the project's reporting life.
    rework_prob / rework_range
        Probability and BAC-relative magnitude of cost-only rework at a WP.
    recovery_premium
        Incremental cost pressure when technical progress is accelerated.
    """

    g_probs: Mapping[str, float]
    g_tail_scale: float
    cost_mean: float
    cost_sd: float
    shock_events: float
    shock_range: Tuple[float, float]
    drift_mean: float
    drift_sd: float
    rework_prob: float
    rework_range: Tuple[float, float]
    recovery_premium: float


# Named scenarios, in generation order. Each becomes one project; the project's
# ``scenario`` column carries the key. Tune a scenario by editing its values
# here; add one by adding an entry. A scenario's random stream depends on its
# *name* and the master seed, not its position, so adding scenarios does not
# change the others' results (project_id numbering does shift).
SCENARIOS = {
    "nominal": ScenarioConfig(
        g_probs={
            "on_time": 0.55,
            "minor_delay": 0.16,
            "slow": 0.08,
            "ahead": 0.08,
            "recover": 0.08,
            "stall": 0.05,
        },
        g_tail_scale=0.85,
        cost_mean=1.00,
        cost_sd=0.045,
        shock_events=1.0,
        shock_range=(0.03, 0.10),
        drift_mean=0.00,
        drift_sd=0.025,
        rework_prob=0.04,
        rework_range=(0.005, 0.020),
        recovery_premium=0.03,
    ),
    "schedule_slip": ScenarioConfig(
        g_probs={
            "on_time": 0.15,
            "minor_delay": 0.26,
            "slow": 0.25,
            "ahead": 0.02,
            "recover": 0.15,
            "stall": 0.17,
        },
        g_tail_scale=1.25,
        cost_mean=1.03,
        cost_sd=0.055,
        shock_events=1.5,
        shock_range=(0.04, 0.13),
        drift_mean=0.025,
        drift_sd=0.030,
        rework_prob=0.06,
        rework_range=(0.008, 0.025),
        recovery_premium=0.05,
    ),
    "cost_overrun": ScenarioConfig(
        g_probs={
            "on_time": 0.48,
            "minor_delay": 0.16,
            "slow": 0.08,
            "ahead": 0.08,
            "recover": 0.12,
            "stall": 0.08,
        },
        g_tail_scale=0.90,
        cost_mean=1.14,
        cost_sd=0.070,
        shock_events=2.0,
        shock_range=(0.05, 0.18),
        drift_mean=0.055,
        drift_sd=0.030,
        rework_prob=0.10,
        rework_range=(0.010, 0.035),
        recovery_premium=0.05,
    ),
    "combined_overrun": ScenarioConfig(
        g_probs={
            "on_time": 0.10,
            "minor_delay": 0.22,
            "slow": 0.25,
            "ahead": 0.01,
            "recover": 0.18,
            "stall": 0.24,
        },
        g_tail_scale=1.35,
        cost_mean=1.16,
        cost_sd=0.080,
        shock_events=2.5,
        shock_range=(0.06, 0.22),
        drift_mean=0.070,
        drift_sd=0.035,
        rework_prob=0.13,
        rework_range=(0.012, 0.045),
        recovery_premium=0.08,
    ),
    "early_delay_recovery": ScenarioConfig(
        g_probs={
            "on_time": 0.10,
            "minor_delay": 0.15,
            "slow": 0.08,
            "ahead": 0.03,
            "recover": 0.48,
            "stall": 0.16,
        },
        g_tail_scale=1.15,
        cost_mean=1.06,
        cost_sd=0.055,
        shock_events=1.5,
        shock_range=(0.04, 0.14),
        drift_mean=0.020,
        drift_sd=0.025,
        rework_prob=0.07,
        rework_range=(0.008, 0.028),
        recovery_premium=0.10,
    ),
    "ahead_of_plan": ScenarioConfig(
        g_probs={
            "on_time": 0.28,
            "minor_delay": 0.05,
            "slow": 0.03,
            "ahead": 0.48,
            "recover": 0.12,
            "stall": 0.04,
        },
        g_tail_scale=0.60,
        cost_mean=1.01,
        cost_sd=0.050,
        shock_events=1.0,
        shock_range=(0.03, 0.10),
        drift_mean=0.005,
        drift_sd=0.025,
        rework_prob=0.04,
        rework_range=(0.005, 0.018),
        recovery_premium=0.06,
    ),
    "volatile_execution": ScenarioConfig(
        g_probs={
            "on_time": 0.12,
            "minor_delay": 0.18,
            "slow": 0.14,
            "ahead": 0.12,
            "recover": 0.22,
            "stall": 0.22,
        },
        g_tail_scale=1.30,
        cost_mean=1.06,
        cost_sd=0.095,
        shock_events=3.0,
        shock_range=(0.06, 0.24),
        drift_mean=0.025,
        drift_sd=0.055,
        rework_prob=0.15,
        rework_range=(0.010, 0.050),
        recovery_premium=0.08,
    ),
    "efficient_execution": ScenarioConfig(
        g_probs={
            "on_time": 0.40,
            "minor_delay": 0.08,
            "slow": 0.04,
            "ahead": 0.28,
            "recover": 0.16,
            "stall": 0.04,
        },
        g_tail_scale=0.70,
        cost_mean=0.92,
        cost_sd=0.045,
        shock_events=0.7,
        shock_range=(0.02, 0.08),
        drift_mean=-0.025,
        drift_sd=0.020,
        rework_prob=0.025,
        rework_range=(0.004, 0.015),
        recovery_premium=0.03,
    ),
}


# Master seed of the committed sample in ``synthetic_evm_output/``. Both
# ``generate_portfolio`` and ``generate_evm.py`` default to it.
DEFAULT_SEED = 20260922

# First day of every project's first reporting period (the start of a federal
# fiscal year). Periods are calendar months; each period ends on its month's
# last day.
DEFAULT_START_DATE = "2025-10-01"


# ---------------------------------------------------------------------------
# Engine settings
#
# Every number the engine uses to *shape* a draw lives in the frozen dataclasses
# below, grouped by mechanism. ``DEFAULT_SETTINGS`` reproduces the committed
# sample exactly. Pass a modified copy to ``generate_portfolio(settings=...)``,
# or keep an experiment's overrides in a TOML file and read it with
# ``load_settings``. Ranges are ``(low, high)``: uniform draws for floats, and
# inclusive bounds for whole-month counts.
#
# Numerical tolerances (rounding to cents, floating-point guards) are not
# settings; they stay as named constants beside the code that uses them.
# ---------------------------------------------------------------------------


def _check_range(name: str, bounds: Tuple[float, float], minimum: float | None = None) -> None:
    """Raise ``ValueError`` unless ``bounds`` is an ordered pair above ``minimum``."""
    try:
        low, high = bounds
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (low, high) pair, got {bounds!r}") from None
    if low > high:
        raise ValueError(f"{name} must have low <= high, got {bounds!r}")
    if minimum is not None and low < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {bounds!r}")


def _frozen(name: str, value: object) -> object:
    """A read-only copy of ``value``, refusing any number that is not finite."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _frozen(f"{name}[{k!r}]", v) for k, v in value.items()})
    if isinstance(value, tuple):
        return tuple(_frozen(name, v) for v in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _freeze(settings: object) -> None:
    """Make a settings group's mappings read-only copies and reject non-finite numbers.

    The groups are frozen dataclasses, but a mapping field would still be the
    caller's (or the default's) mutable dict, so an experiment could change the
    defaults of every later run. TOML also accepts ``nan`` and ``inf``, which
    no setting means.
    """
    for f in fields(settings):
        object.__setattr__(settings, f.name, _frozen(f.name, getattr(settings, f.name)))


def _check_probabilities(name: str, probs: Mapping[object, float]) -> None:
    """Raise ``ValueError`` unless ``probs`` holds non-negative weights with a positive sum."""
    if not probs or any(p < 0 for p in probs.values()) or sum(probs.values()) <= 0:
        raise ValueError(f"{name} must be non-negative weights with a positive sum, got {probs!r}")


@dataclass(frozen=True)
class PartitionSettings:
    """How project BAC is split across WBS elements (``engine.partition_bac``).

    Attributes
    ----------
    concentration : Mapping[str, float]
        Symmetric Dirichlet concentration for each Dirichlet-based method. A
        smaller value gives a more uneven split.
    dominant_share_range : tuple of float
        Share of project BAC taken by the one large WBS under ``dominant_wbs``.
    dominant_rest_concentration : float
        Dirichlet concentration that splits the remainder under ``dominant_wbs``.
    """

    concentration: Mapping[str, float] = field(
        default_factory=lambda: {"balanced": 10.0, "moderate": 2.5, "concentrated": 0.70}
    )
    dominant_share_range: Tuple[float, float] = (0.30, 0.45)
    dominant_rest_concentration: float = 1.8

    def __post_init__(self) -> None:
        _freeze(self)
        dirichlet_methods = set(PARTITION_METHODS) - {"dominant_wbs"}
        if set(self.concentration) != dirichlet_methods:
            raise ValueError(f"concentration must name exactly {sorted(dirichlet_methods)}")
        if any(alpha <= 0 for alpha in self.concentration.values()):
            raise ValueError("partition concentrations must be positive")
        _check_range("dominant_share_range", self.dominant_share_range, minimum=0.0)
        if self.dominant_share_range[1] >= 1.0:
            raise ValueError("dominant_share_range must stay below 1")
        if self.dominant_rest_concentration <= 0:
            raise ValueError("dominant_rest_concentration must be positive")


@dataclass(frozen=True)
class WbsTreeSettings:
    """Shape of the dotted WBS tree around the simulated leaf elements (``native.build_leaf_ids``).

    The project root is ``1``; its children (level 2) group the simulated
    elements, which become level-3 leaves.

    Attributes
    ----------
    group_count_range : tuple of int
        Inclusive bounds on the number of level-2 elements (capped at the
        number of leaves).
    """

    group_count_range: Tuple[int, int] = (2, 4)

    def __post_init__(self) -> None:
        _freeze(self)
        _check_range("group_count_range", self.group_count_range, minimum=1)


@dataclass(frozen=True)
class WbsWindowSettings:
    """Planned WBS windows across the baseline (``engine.make_wbs_windows``).

    Attributes
    ----------
    start_spread_fraction : float
        Nominal WBS starts are spread evenly over this leading fraction of the
        baseline.
    start_jitter_months : int
        Each nominal start moves by a whole number of months drawn uniformly
        from ``[-start_jitter_months, +start_jitter_months]``.
    span_months_range : tuple of int
        Inclusive bounds on a window's length in months (shortened when the
        baseline ends first).
    """

    start_spread_fraction: float = 0.68
    start_jitter_months: int = 3
    span_months_range: Tuple[int, int] = (10, 30)

    def __post_init__(self) -> None:
        _freeze(self)
        if not 0.0 <= self.start_spread_fraction <= 1.0:
            raise ValueError("start_spread_fraction must be in [0, 1]")
        if self.start_jitter_months < 0:
            raise ValueError("start_jitter_months must be non-negative")
        _check_range("span_months_range", self.span_months_range, minimum=1)


@dataclass(frozen=True)
class WorkPackageSettings:
    """Count, budget, timing and cost efficiency of latent work packages.

    Used by ``engine.build_wbs_plan``. The expected WP count of a WBS is
    ``count_base + count_scale * sqrt(max(size_ratio, min_size_ratio))``, where
    ``size_ratio`` is WBS BAC over mean WBS BAC; a normal deviation with
    ``count_noise_sd`` is added before rounding and clipping to ``count_range``.

    Attributes
    ----------
    count_base, count_scale, min_size_ratio, count_noise_sd : float
        Terms of the expected-count formula above.
    count_range : tuple of int
        Inclusive bounds on the number of WPs in one WBS.
    bac_concentration : float
        Symmetric Dirichlet concentration splitting WBS BAC across its WPs.
    duration_months, duration_probs : tuple
        Planned WP duration distribution; pairs element for element.
    start_jitter_months : int
        Whole-month jitter on a WP's planned start, drawn from
        ``[-start_jitter_months, +start_jitter_months]``.
    cost_factor_bounds : tuple of float
        Clip applied to the scenario's normal draw of WP cost efficiency.
    """

    count_base: float = 7.0
    count_scale: float = 4.5
    min_size_ratio: float = 0.1
    count_noise_sd: float = 2.0
    count_range: Tuple[int, int] = (5, 20)
    bac_concentration: float = 1.6
    duration_months: Tuple[int, ...] = WP_DURATION_MONTHS
    duration_probs: Tuple[float, ...] = WP_DURATION_PROBS
    start_jitter_months: int = 2
    cost_factor_bounds: Tuple[float, float] = (0.72, 1.45)

    def __post_init__(self) -> None:
        _freeze(self)
        _check_range("count_range", self.count_range, minimum=1)
        if self.count_noise_sd < 0 or self.min_size_ratio <= 0:
            raise ValueError("count_noise_sd must be >= 0 and min_size_ratio > 0")
        if self.bac_concentration <= 0:
            raise ValueError("bac_concentration must be positive")
        if len(self.duration_months) != len(self.duration_probs):
            raise ValueError("duration_months and duration_probs must have the same length")
        if any(m < 1 or m != int(m) for m in self.duration_months):
            raise ValueError("duration_months must be whole months of at least 1")
        _check_probabilities("duration_probs", dict(enumerate(self.duration_probs)))
        if not math.isclose(sum(self.duration_probs), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("duration_probs must sum to 1")
        if self.start_jitter_months < 0:
            raise ValueError("start_jitter_months must be non-negative")
        _check_range("cost_factor_bounds", self.cost_factor_bounds, minimum=0.0)


@dataclass(frozen=True)
class SpreadSettings:
    """Shapes of a WP's planned resource curve (``engine._spread_weights``).

    Attributes
    ----------
    exp_rate_range : tuple of float
        Exponential rate for ``front_loaded`` and ``back_loaded`` curves.
    middle_center_range, middle_width_range : tuple of float
        Center and width, as fractions of the WP, of the ``middle_peak`` bell.
    first_peak_center_range, second_peak_center_range : tuple of float
        Centers of the two ``two_peak`` bells.
    peak_width_range : tuple of float
        Width of each ``two_peak`` bell.
    peak_mix_range : tuple of float
        Weight on the first ``two_peak`` bell.
    tail_floor_share : float
        Floor added to every month, as a share of the curve's mean, so the
        tails are never exactly zero.
    """

    exp_rate_range: Tuple[float, float] = (1.2, 2.8)
    middle_center_range: Tuple[float, float] = (0.42, 0.58)
    middle_width_range: Tuple[float, float] = (0.16, 0.28)
    first_peak_center_range: Tuple[float, float] = (0.20, 0.38)
    second_peak_center_range: Tuple[float, float] = (0.62, 0.82)
    peak_width_range: Tuple[float, float] = (0.10, 0.20)
    peak_mix_range: Tuple[float, float] = (0.35, 0.65)
    tail_floor_share: float = 0.03

    def __post_init__(self) -> None:
        _freeze(self)
        _check_range("exp_rate_range", self.exp_rate_range, minimum=0.0)
        _check_range("middle_center_range", self.middle_center_range, minimum=0.0)
        _check_range("middle_width_range", self.middle_width_range, minimum=0.0)
        _check_range("first_peak_center_range", self.first_peak_center_range, minimum=0.0)
        _check_range("second_peak_center_range", self.second_peak_center_range, minimum=0.0)
        _check_range("peak_width_range", self.peak_width_range, minimum=0.0)
        _check_range("peak_mix_range", self.peak_mix_range, minimum=0.0)
        if self.middle_width_range[0] <= 0 or self.peak_width_range[0] <= 0:
            raise ValueError("bell widths must be positive")
        if self.peak_mix_range[1] > 1.0:
            raise ValueError("peak_mix_range must stay within [0, 1]")
        if self.tail_floor_share < 0:
            raise ValueError("tail_floor_share must be non-negative")


@dataclass(frozen=True)
class EvtSettings:
    """Earned-value technique mix and milestone shape.

    Attributes
    ----------
    one_month_probs, two_month_probs, longer_probs : Mapping[str, float]
        EVT weights for WPs of one month, two months, and three or more months.
        0/100 is offered only to one-month WPs and 50/50 only to two-month WPs.
    milestone_count_range : tuple of int
        Inclusive bounds on the number of weighted milestones (capped at the
        WP's duration).
    milestone_weight_jitter : float
        Each milestone's weight is its planned resources times a uniform factor
        in ``[1 - jitter, 1 + jitter]``.
    """

    one_month_probs: Mapping[str, float] = field(
        default_factory=lambda: {"0_100": 0.35, "percent_complete": 0.50, "loe": 0.15}
    )
    two_month_probs: Mapping[str, float] = field(
        default_factory=lambda: {
            "50_50": 0.25,
            "weighted_milestone": 0.20,
            "percent_complete": 0.45,
            "loe": 0.10,
        }
    )
    longer_probs: Mapping[str, float] = field(
        default_factory=lambda: {"weighted_milestone": 0.34, "percent_complete": 0.54, "loe": 0.12}
    )
    milestone_count_range: Tuple[int, int] = (2, 5)
    milestone_weight_jitter: float = 0.15

    def __post_init__(self) -> None:
        _freeze(self)
        allowed = {
            "one_month_probs": {"0_100", "percent_complete", "loe"},
            "two_month_probs": {"50_50", "weighted_milestone", "percent_complete", "loe"},
            "longer_probs": {"weighted_milestone", "percent_complete", "loe"},
        }
        for name, evts in allowed.items():
            probs = getattr(self, name)
            _check_probabilities(name, probs)
            if not set(probs) <= evts:
                raise ValueError(f"{name} may only name {sorted(evts)}, got {sorted(probs)}")
        _check_range("milestone_count_range", self.milestone_count_range, minimum=1)
        if not 0.0 <= self.milestone_weight_jitter < 1.0:
            raise ValueError("milestone_weight_jitter must be in [0, 1)")


@dataclass(frozen=True)
class TimeWarpSettings:
    """Parameters of the actual-progress time warp ``g(t)`` (``engine._choose_g_profile``).

    All values are in units of planned WP duration or as progress rates (1.0
    is the planned rate).

    Attributes
    ----------
    right_tail : Mapping[str, Mapping[str, float]]
        Beta right-tail specs for the four delay draws; see ``G_RIGHT_TAIL``.
    tail_caps : Mapping[str, float]
        Upper cap on each right-tail draw, so a heavy tail cannot produce an
        absurd WP.
    ahead_rate_range : tuple of float
        Progress rate of ``ahead`` WPs.
    recover_break_range : tuple of float
        Point in the WP where ``recover`` switches from its slow to its fast rate.
    recover_late_rate_range : tuple of float
        Fast rate after the ``recover`` break.
    stall_start_range : tuple of float
        Progress at which a ``stall`` begins.
    stall_post_rate_range : tuple of float
        Progress rate after a stall ends.
    """

    right_tail: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: {name: dict(spec) for name, spec in G_RIGHT_TAIL.items()}
    )
    tail_caps: Mapping[str, float] = field(
        default_factory=lambda: {
            "minor_delay": 0.75,
            "slow_slip": 1.00,
            "recover_early_slip": 1.00,
            "stall_length": 0.90,
        }
    )
    ahead_rate_range: Tuple[float, float] = (1.05, 1.25)
    recover_break_range: Tuple[float, float] = (0.30, 0.60)
    recover_late_rate_range: Tuple[float, float] = (1.04, 1.32)
    stall_start_range: Tuple[float, float] = (0.18, 0.55)
    stall_post_rate_range: Tuple[float, float] = (0.95, 1.25)

    def __post_init__(self) -> None:
        _freeze(self)
        expected = set(G_RIGHT_TAIL)
        if set(self.right_tail) != expected or set(self.tail_caps) != expected:
            raise ValueError(f"right_tail and tail_caps must name exactly {sorted(expected)}")
        for name, spec in self.right_tail.items():
            if set(spec) != {"low", "span", "a", "b"}:
                raise ValueError(f"right_tail[{name!r}] must have keys low, span, a, b")
            if spec["a"] <= 0 or spec["b"] <= 0 or spec["low"] < 0 or spec["span"] <= 0:
                raise ValueError(f"right_tail[{name!r}] has an invalid value: {spec!r}")
        if any(cap <= 0 for cap in self.tail_caps.values()):
            raise ValueError("tail_caps must be positive")
        _check_range("ahead_rate_range", self.ahead_rate_range, minimum=1.0)
        _check_range("recover_break_range", self.recover_break_range, minimum=0.0)
        _check_range("recover_late_rate_range", self.recover_late_rate_range, minimum=0.0)
        _check_range("stall_start_range", self.stall_start_range, minimum=0.0)
        _check_range("stall_post_rate_range", self.stall_post_rate_range, minimum=0.0)
        if self.recover_late_rate_range[0] <= 0 or self.stall_post_rate_range[0] <= 0:
            raise ValueError("progress rates must be positive")


@dataclass(frozen=True)
class CostSettings:
    """Shape of cost noise, shocks and rework, shared by every scenario.

    The *levels* of these effects (drift, shock size and frequency, rework
    probability and size) are scenario fields on ``ScenarioConfig``.

    Attributes
    ----------
    period_noise_sd : float
        Standard deviation of the project-wide monthly log-normal cost noise.
    shock_length_range : tuple of int
        Inclusive bounds on a cost shock's length in months.
    period_effect_bounds : tuple of float
        Clip on the combined project-wide monthly cost multiplier.
    wp_month_noise_sd : float
        Standard deviation of the WP-by-month log-normal AC noise.
    rework_length_range : tuple of int
        Inclusive bounds on a rework event's length in months.
    rework_spread_range : tuple of float
        Uniform range of the raw monthly weights that spread one rework event.
    standing_share_range : tuple of float
        Uniform range of a WP's standing share: the part of its budgeted cost
        that pays for a crew kept on the job. That part is spent evenly over
        the planned duration and keeps accruing, at the same monthly rate, for
        every month the WP stays open, earning or not. The rest follows the
        resource curve. LOE WPs have no standing share. The default, ``(0, 0)``,
        turns standing cost off.
    """

    period_noise_sd: float = 0.012
    shock_length_range: Tuple[int, int] = (1, 3)
    period_effect_bounds: Tuple[float, float] = (0.70, 1.60)
    wp_month_noise_sd: float = 0.010
    rework_length_range: Tuple[int, int] = (1, 2)
    rework_spread_range: Tuple[float, float] = (0.8, 1.2)
    standing_share_range: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        _freeze(self)
        if self.period_noise_sd < 0 or self.wp_month_noise_sd < 0:
            raise ValueError("noise standard deviations must be non-negative")
        _check_range("shock_length_range", self.shock_length_range, minimum=1)
        _check_range("period_effect_bounds", self.period_effect_bounds, minimum=0.0)
        _check_range("rework_length_range", self.rework_length_range, minimum=1)
        _check_range("rework_spread_range", self.rework_spread_range, minimum=0.0)
        if self.rework_spread_range[1] <= 0:
            raise ValueError("rework_spread_range must allow a positive weight")
        _check_range("standing_share_range", self.standing_share_range, minimum=0.0)
        if self.standing_share_range[1] > 1.0:
            raise ValueError("standing_share_range must stay within [0, 1]")


@dataclass(frozen=True)
class ProjectPaceSettings:
    """Project-wide slowdowns shared by every WP (``engine.make_project_pace``).

    A slowdown is a run of months in which all of a project's work moves at a
    fraction of its usual pace, for example a funding gap, a site closure or a
    shared resource shortage. It scales how much working time a calendar month
    provides, so each WP's own ``g(t)`` is unchanged and simply takes longer.
    LOE earns by calendar time and is not affected.

    Attributes
    ----------
    events_per_year : float
        Poisson mean number of slowdowns per year. The default, 0, turns
        project-wide slowdowns off.
    length_months_range : tuple of int
        Inclusive bounds on a slowdown's length in months.
    pace_range : tuple of float
        Uniform range of the pace during a slowdown: 1 is the usual pace and 0
        a full stop. Overlapping slowdowns multiply.
    """

    events_per_year: float = 0.0
    length_months_range: Tuple[int, int] = (2, 6)
    pace_range: Tuple[float, float] = (0.0, 0.7)

    def __post_init__(self) -> None:
        _freeze(self)
        if self.events_per_year < 0:
            raise ValueError("events_per_year must be non-negative")
        _check_range("length_months_range", self.length_months_range, minimum=1)
        _check_range("pace_range", self.pace_range, minimum=0.0)
        if self.pace_range[1] > 1.0:
            raise ValueError("pace_range must stay within [0, 1]")


@dataclass(frozen=True)
class LogicSettings:
    """Finish-to-Start network within and across WBS elements.

    Links within an element come from ``engine._assign_fs_relationships``;
    links across elements from ``engine.link_across_wbs``.

    Attributes
    ----------
    profiles : Mapping[str, Mapping[str, float]]
        WBS logic archetypes; see ``WBS_LOGIC_PROFILES``.
    predecessor_gap_scale_months : float
        A candidate predecessor is chosen with weight ``exp(-gap / scale)``,
        where ``gap`` is the months between its planned finish and the
        successor's planned start, so closer predecessors are preferred.
    cross_wbs_link_probability : float
        Chance that a WP also waits for a predecessor in another WBS element,
        chosen by the same rule and in addition to any predecessor in its own.
        The default, 0, keeps all logic inside one element.
    """

    profiles: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: {name: dict(spec) for name, spec in WBS_LOGIC_PROFILES.items()}
    )
    predecessor_gap_scale_months: float = 2.0
    cross_wbs_link_probability: float = 0.0

    def __post_init__(self) -> None:
        _freeze(self)
        _check_probabilities(
            "logic profile weights", {name: p["weight"] for name, p in self.profiles.items()}
        )
        for name, spec in self.profiles.items():
            if set(spec) != {"weight", "link_probability"}:
                raise ValueError(f"profiles[{name!r}] must have keys weight, link_probability")
            if not 0.0 <= spec["link_probability"] <= 1.0:
                raise ValueError(f"profiles[{name!r}] link_probability must be in [0, 1]")
        if self.predecessor_gap_scale_months <= 0:
            raise ValueError("predecessor_gap_scale_months must be positive")
        if not 0.0 <= self.cross_wbs_link_probability <= 1.0:
            raise ValueError("cross_wbs_link_probability must be in [0, 1]")


@dataclass(frozen=True)
class GeneratorSettings:
    """Every engine setting, grouped by mechanism.

    ``GeneratorSettings()`` equals ``DEFAULT_SETTINGS`` and reproduces the
    committed sample. Change one group with ``dataclasses.replace``, for example
    ``replace(DEFAULT_SETTINGS, cost=replace(DEFAULT_SETTINGS.cost,
    period_noise_sd=0.02))``, or read overrides from TOML with ``load_settings``.
    """

    partition: PartitionSettings = field(default_factory=PartitionSettings)
    wbs_tree: WbsTreeSettings = field(default_factory=WbsTreeSettings)
    wbs_windows: WbsWindowSettings = field(default_factory=WbsWindowSettings)
    work_packages: WorkPackageSettings = field(default_factory=WorkPackageSettings)
    spread: SpreadSettings = field(default_factory=SpreadSettings)
    evt: EvtSettings = field(default_factory=EvtSettings)
    time_warp: TimeWarpSettings = field(default_factory=TimeWarpSettings)
    cost: CostSettings = field(default_factory=CostSettings)
    logic: LogicSettings = field(default_factory=LogicSettings)
    project_pace: ProjectPaceSettings = field(default_factory=ProjectPaceSettings)


DEFAULT_SETTINGS = GeneratorSettings()


def _coerce(value: object, default: object) -> object:
    """Convert a TOML value to the type of the default it replaces."""
    if isinstance(default, tuple) and isinstance(value, list):
        return tuple(value)
    if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def settings_from_mapping(overrides: Mapping[str, Mapping[str, object]]) -> GeneratorSettings:
    """Build settings from defaults plus nested overrides.

    Parameters
    ----------
    overrides : Mapping
        Top-level keys are ``GeneratorSettings`` field names (``cost``,
        ``time_warp``, ...); each value maps that group's field names to new
        values. Fields left out keep their defaults. A mapping-valued field such
        as ``evt.longer_probs`` is replaced whole, not merged.

    Returns
    -------
    GeneratorSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a group or field name is unknown, or a value fails validation.
    """
    groups = {f.name: getattr(DEFAULT_SETTINGS, f.name) for f in fields(GeneratorSettings)}
    unknown = sorted(set(overrides) - set(groups))
    if unknown:
        raise ValueError(f"Unknown settings groups: {unknown}")

    replaced = {}
    for group_name, group_overrides in overrides.items():
        default_group = groups[group_name]
        known = {f.name for f in fields(default_group)}
        bad = sorted(set(group_overrides) - known)
        if bad:
            raise ValueError(f"Unknown settings in [{group_name}]: {bad}")
        changes = {
            name: _coerce(value, getattr(default_group, name))
            for name, value in group_overrides.items()
        }
        replaced[group_name] = replace(default_group, **changes)
    return replace(DEFAULT_SETTINGS, **replaced)


def load_settings(path: str | Path) -> GeneratorSettings:
    """Read setting overrides from a TOML file.

    Each TOML table is a settings group, for example::

        [cost]
        period_noise_sd = 0.02
        shock_length_range = [1, 4]

    Parameters
    ----------
    path : str or pathlib.Path
        TOML file of overrides.

    Returns
    -------
    GeneratorSettings
        Defaults with the file's overrides applied.
    """
    with Path(path).open("rb") as handle:
        return settings_from_mapping(tomllib.load(handle))


def settings_to_dict(settings: GeneratorSettings) -> dict:
    """Return the settings as plain nested dicts and lists, ready for JSON or a manifest."""

    def plain(value: object) -> object:
        if is_dataclass(value):
            return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, Mapping):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return [plain(v) for v in value]
        return value

    return plain(settings)
