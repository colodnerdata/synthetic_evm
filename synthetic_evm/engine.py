"""Latent work-package planning and simulation engine.

The public dataset intentionally contains only project totals, WBS totals, and
incremental WBS/month PV-EV-AC. Work packages exist only inside this module.

Pipeline (``generator.generate_portfolio`` drives it):

1. ``build_wbs_plan`` -- build every latent work package (WP) for a WBS,
   including its schedule time warp ``g(t)``.
2. ``_assign_fs_relationships`` (called from ``build_wbs_plan``) -- add simple
   zero-lag Finish-to-Start logic for the WBS's logic archetype and propagate
   dependency-constrained actual starts.
3. ``assign_standing_shares``, ``link_across_wbs`` and
   ``resolve_project_schedule`` -- add the project-level conditions (standing
   cost, links between WBS elements, project-wide slowdowns) and settle every
   actual start. All three conditions are off by default.
4. ``simulate_wbs`` -- simulate monthly PV/EV/AC, only through the project
   horizon that steps 1-3 made knowable.

That means the caller never chooses an arbitrary reporting horizon. A project
runs through the planned duration (60 months by default) at minimum so its
entire PMB is present, and extends only as far as needed when EV finishes late.

Conventions used throughout this module
---------------------------------------
* ``planned_start`` / ``actual_start`` are **zero-based** month indices, so
  index 0 is project month 1. Values returned by ``*_completion_month`` are
  **one-based** accounting months. ``start + elapsed_months`` is therefore both
  "the one-based month the WP finishes in" and "the zero-based index of the
  first month after it" -- the identity the FS logic relies on.
* PV, EV and AC arrays are *incremental* per month, never cumulative.
* Randomness: every function takes the caller's ``numpy.random.Generator``.
  Draw order is part of the reproducibility contract -- adding or reordering a
  draw changes every downstream result for a given seed.

EVT abbreviations: ``0_100`` and ``50_50`` are the fixed-split earned-value
techniques; ``weighted_milestone`` earns at milestone months; ``percent_complete``
earns along the resource curve; ``loe`` is level-of-effort (earns with the
passage of time, ignoring ``g(t)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Tuple

import numpy as np

from .config import (
    DEFAULT_SETTINGS,
    SPREAD_PROFILES,
    CostSettings,
    EvtSettings,
    GeneratorSettings,
    LogicSettings,
    PartitionSettings,
    ProjectPaceSettings,
    ScenarioConfig,
    SpreadSettings,
    TimeWarpSettings,
    WbsWindowSettings,
)

# Numerical guards, not modelling choices.
# Slack when rounding a fractional completion time up to whole months, so a
# value such as 3.0000000000004 months does not become 4.
COMPLETION_EPSILON = 1e-12
# A WP month counts as active for rework when it consumes more than this
# absolute amount and more than this share of WP BAC.
ACTIVE_ABS_THRESHOLD = 1e-9
ACTIVE_BAC_SHARE_THRESHOLD = 1e-8
MONTHS_PER_YEAR = 12
# Slowdowns are drawn over this many planned durations; work still open after
# that runs at its usual pace, so every project finishes.
PACE_PLAN_MULTIPLE = 3


@dataclass
class WorkPackagePlan:
    """Internal parameters for one latent work package.

    bac / planned_start / duration
        Budget (currency units), zero-based planned start month, and planned
        length in months.
    evt
        Earned-value technique; see the module docstring.
    resource_weights
        Length-``duration`` weights summing to 1: how the budget is *consumed*
        (drives AC).
    pv_weights
        Length-``duration`` weights summing to 1: how value is *earned*
        (drives PV and EV). Equal to ``resource_weights`` for percent-complete
        and LOE; spiky for 0/100, 50/50 and weighted milestones.
    g_kind / g_params
        The schedule time warp ``g(t)`` -- see ``_choose_g_profile``.
    cost_factor
        Persistent cost efficiency; above 1.0 the WP costs more than budgeted.

    ``predecessor_idx`` is an optional zero-lag Finish-to-Start predecessor
    within the containing WBS. ``actual_start`` is resolved after the full WBS
    network is built so predecessor delay can propagate into successor work.
    ``cross_predecessor`` is an optional second predecessor in another WBS
    element, as ``(element index, WP index)`` within the project.

    ``standing_share`` is the part of the budgeted cost that accrues by the
    month while the WP is open (``config.CostSettings.standing_share_range``).
    ``project_pace`` holds the project's working time per calendar month, the
    same array for every WP; ``None`` means every month is a full month.

    The links are published as baseline logic; everything about execution is
    latent and never enters the public dataset.
    """
    bac: float
    planned_start: int  # zero-based month index
    duration: int
    evt: str
    resource_weights: np.ndarray
    pv_weights: np.ndarray
    g_kind: str
    g_params: Mapping[str, float]
    cost_factor: float
    predecessor_idx: int | None = None
    actual_start: int | None = None  # zero-based; resolved after FS links are assigned
    cross_predecessor: Tuple[int, int] | None = None
    standing_share: float = 0.0
    project_pace: np.ndarray | None = None


@dataclass
class WbsPlan:
    """Latent work packages for one WBS element."""

    bac: float
    logic_type: str
    work_packages: List[WorkPackagePlan]

    @property
    def ev_completion_month(self) -> int:
        """One-based month in which this WBS earns its final EV."""
        return max(work_package_completion_month(wp) for wp in self.work_packages)


@dataclass
class WbsSimulation:
    """Aggregated incremental monthly values produced by latent WPs."""

    pv: np.ndarray
    ev: np.ndarray
    ac: np.ndarray


def _normalize(values: np.ndarray) -> np.ndarray:
    """Return non-negative weights normalized to 1.0."""
    x = np.clip(np.asarray(values, dtype=float), 0.0, None)
    total = x.sum()
    if total <= 0:
        return np.full(len(x), 1.0 / len(x))
    return x / total


def _choice_from_probs(rng: np.random.Generator, probs: Mapping[str, float]) -> str:
    """Choose a label using a dictionary of probability weights."""
    names = list(probs)
    p = np.array([probs[name] for name in names], dtype=float)
    p /= p.sum()
    return str(rng.choice(names, p=p))


def partition_bac(
    total_bac: float,
    n_wbs: int,
    method: str,
    rng: np.random.Generator,
    settings: PartitionSettings = DEFAULT_SETTINGS.partition,
) -> np.ndarray:
    """Partition project BAC across WBS elements using several concentration styles.

    Shares are Dirichlet draws; a smaller concentration parameter gives a more
    uneven split. With the default ``settings``:

    ``balanced``      Dirichlet(10)  -- shares near 1/n.
    ``moderate``      Dirichlet(2.5) -- noticeable spread.
    ``concentrated``  Dirichlet(0.7) -- a few WBS elements hold most of the BAC.
    ``dominant_wbs``  one random WBS takes 30-45%; the rest share the remainder.

    Returns an array of length ``n_wbs`` summing to ``total_bac`` (before the
    caller's cent rounding).
    """
    if method in settings.concentration:
        weights = rng.dirichlet(np.full(n_wbs, float(settings.concentration[method])))
    elif method == "dominant_wbs":
        dominant_idx = int(rng.integers(0, n_wbs))
        dominant_share = float(rng.uniform(*settings.dominant_share_range))
        rest = rng.dirichlet(np.full(n_wbs - 1, settings.dominant_rest_concentration)) * (
            1.0 - dominant_share
        )
        weights = np.empty(n_wbs, dtype=float)
        weights[dominant_idx] = dominant_share
        weights[np.arange(n_wbs) != dominant_idx] = rest
    else:
        raise ValueError(f"Unknown BAC partition method: {method}")

    return total_bac * weights / weights.sum()


def make_wbs_windows(
    n_wbs: int,
    plan_months: int,
    rng: np.random.Generator,
    settings: WbsWindowSettings = DEFAULT_SETTINGS.wbs_windows,
) -> List[Tuple[int, int]]:
    """Create overlapping planned WBS windows spanning the full baseline.

    Returns one ``(start, end)`` pair per WBS as zero-based inclusive month
    indices. With the default ``settings``, starts are spread evenly over the
    first 68% of the baseline with +/-3 months of jitter (the first WBS always
    starts at month 0) and each window spans 10-30 months. The last window is
    forced to end on the final baseline month so the PMB actually reaches the
    stated finish.
    """
    nominal_starts = np.linspace(0, int(plan_months * settings.start_spread_fraction), n_wbs)
    jitter = settings.start_jitter_months
    span_low, span_high = settings.span_months_range
    windows: List[Tuple[int, int]] = []

    for i, nominal in enumerate(nominal_starts):
        start = int(
            np.clip(round(nominal) + int(rng.integers(-jitter, jitter + 1)), 0, plan_months - 1)
        )
        if i == 0:
            start = 0

        remaining = plan_months - start
        min_span = min(span_low, remaining)
        max_span = min(span_high, remaining)
        span = max_span if max_span <= min_span else int(rng.integers(min_span, max_span + 1))
        end = min(plan_months - 1, start + span - 1)
        windows.append((start, end))

    # Make the PMB actually reach the stated project finish.
    last_start, _ = windows[-1]
    windows[-1] = (last_start, plan_months - 1)
    return windows


def _spread_weights(
    duration: int,
    profile: str,
    rng: np.random.Generator,
    settings: SpreadSettings = DEFAULT_SETTINGS.spread,
) -> np.ndarray:
    """Generate the WP's underlying planned resource/budget consumption profile.

    ``profile`` is one of ``config.SPREAD_PROFILES``. Returns ``duration``
    non-negative weights summing to 1 (a single-month WP is always ``[1.0]``).
    """
    if duration == 1:
        return np.array([1.0])

    x = np.linspace(0.0, 1.0, duration)
    if profile == "uniform":
        weights = np.ones(duration)
    elif profile == "front_loaded":
        weights = np.exp(-float(rng.uniform(*settings.exp_rate_range)) * x)
    elif profile == "back_loaded":
        weights = np.exp(float(rng.uniform(*settings.exp_rate_range)) * x)
    elif profile == "middle_peak":
        center = float(rng.uniform(*settings.middle_center_range))
        width = float(rng.uniform(*settings.middle_width_range))
        weights = np.exp(-0.5 * ((x - center) / width) ** 2)
    elif profile == "two_peak":
        c1 = float(rng.uniform(*settings.first_peak_center_range))
        c2 = float(rng.uniform(*settings.second_peak_center_range))
        w1 = float(rng.uniform(*settings.peak_width_range))
        w2 = float(rng.uniform(*settings.peak_width_range))
        mix = float(rng.uniform(*settings.peak_mix_range))
        weights = (
            mix * np.exp(-0.5 * ((x - c1) / w1) ** 2)
            + (1.0 - mix) * np.exp(-0.5 * ((x - c2) / w2) ** 2)
        )
    else:
        raise ValueError(f"Unknown spread profile: {profile}")

    # Avoid mathematically pristine tails while preserving the broad shape.
    weights += settings.tail_floor_share * weights.mean()
    return _normalize(weights)


def _choose_evt(
    duration: int,
    rng: np.random.Generator,
    settings: EvtSettings = DEFAULT_SETTINGS.evt,
) -> str:
    """Choose an EVT with short-duration techniques restricted to short WPs.

    0/100 is only credible for a one-month WP and 50/50 for two months;
    anything longer chooses among weighted milestone, percent complete and LOE.
    The weights for each duration class come from ``settings``.
    """
    if duration == 1:
        probs = settings.one_month_probs
    elif duration == 2:
        probs = settings.two_month_probs
    else:
        probs = settings.longer_probs
    names = list(probs)
    p = np.array([probs[name] for name in names], dtype=float)
    return str(rng.choice(names, p=p / p.sum()))


def _planned_pv_weights(
    duration: int,
    evt: str,
    resource_weights: np.ndarray,
    rng: np.random.Generator,
    settings: EvtSettings = DEFAULT_SETTINGS.evt,
) -> np.ndarray:
    """Convert the WP's resource plan into its scheduled-value earning profile.

    Returns ``duration`` weights summing to 1 giving the share of WP BAC earned
    in each planned month. Percent-complete and LOE earn exactly as resources
    are consumed; 0/100 earns everything in the last month; 50/50 earns half in
    the first and half in the last; weighted milestones earn at randomly
    chosen months (2-5 by default, always including the last), each milestone
    weighted by the resources planned since the previous one, +/-15% by default.
    """
    if evt in {"percent_complete", "loe"}:
        return resource_weights.copy()

    if evt == "0_100":
        weights = np.zeros(duration)
        weights[-1] = 1.0
        return weights

    if evt == "50_50":
        weights = np.zeros(duration)
        weights[0] = 0.5
        weights[-1] += 0.5
        return weights

    if evt == "weighted_milestone":
        if duration <= 2:
            milestone_months = np.arange(duration)
        else:
            low, high = settings.milestone_count_range
            n_milestones = int(rng.integers(min(low, duration), min(high, duration) + 1))
            candidates = np.arange(duration - 1)
            take = min(n_milestones - 1, len(candidates))
            chosen = rng.choice(candidates, size=take, replace=False) if take else np.array([], dtype=int)
            milestone_months = np.sort(np.r_[chosen, duration - 1])

        milestone_weights = []
        prior = 0
        for month in milestone_months:
            planned_resource = resource_weights[prior : month + 1].sum()
            jitter = settings.milestone_weight_jitter
            milestone_weights.append(planned_resource * float(rng.uniform(1.0 - jitter, 1.0 + jitter)))
            prior = month + 1

        weights = np.zeros(duration)
        weights[milestone_months] = _normalize(np.array(milestone_weights))
        return weights

    raise ValueError(f"Unknown EVT: {evt}")


def _right_tail_draw(
    name: str,
    tail_scale: float,
    rng: np.random.Generator,
    cap: float | None = None,
    settings: TimeWarpSettings = DEFAULT_SETTINGS.time_warp,
) -> float:
    """Draw a positive schedule effect with a long but thinning right tail.

    The beta distributions in ``settings.right_tail`` (default
    ``config.G_RIGHT_TAIL``) have ``a < b``. Most draws are
    therefore near the low end, while a minority extend substantially farther
    to the right. ``tail_scale`` lets the scenario change severity without
    changing the basic shape.
    """
    spec = settings.right_tail[name]
    value = float(spec["low"] + tail_scale * spec["span"] * rng.beta(spec["a"], spec["b"]))
    if cap is not None:
        value = min(value, cap)
    return value


def _choose_g_profile(
    cfg: ScenarioConfig,
    rng: np.random.Generator,
    settings: TimeWarpSettings = DEFAULT_SETTINGS.time_warp,
) -> Tuple[str, dict]:
    """Select and parameterize a monotone actual-progress time warp g(t).

    Delay magnitudes are deliberately right-tailed: most WPs see little or
    moderate schedule distortion, while a smaller population sees much larger
    slips. This produces the kind of asymmetric completion-time distribution
    seen in real portfolios without simply making every WP uniformly late.
    """
    kind = _choice_from_probs(rng, cfg.g_probs)
    caps = settings.tail_caps

    def tail(name: str) -> float:
        return _right_tail_draw(name, cfg.g_tail_scale, rng, cap=caps[name], settings=settings)

    if kind == "on_time":
        params = {}
    elif kind == "minor_delay":
        params = {"delay": tail("minor_delay")}
    elif kind == "slow":
        # Parameterize slow work in terms of completion-time slip, then convert
        # to the linear rate used by g(t). A slip of 0.30 means the WP takes
        # roughly 1.30 times its planned duration before FS propagation.
        slip = tail("slow_slip")
        params = {"rate": float(1.0 / (1.0 + slip))}
    elif kind == "ahead":
        # Ahead-of-plan work remains possible, but the upper tail is intentionally
        # modest compared with the delay tail.
        params = {"rate": float(rng.uniform(*settings.ahead_rate_range))}
    elif kind == "recover":
        early_slip = tail("recover_early_slip")
        params = {
            "break_x": float(rng.uniform(*settings.recover_break_range)),
            "early_rate": float(1.0 / (1.0 + early_slip)),
            # Recovery can claw back some delay, but late rates are capped
            # modestly so completion times stay naturally right-shifted.
            "late_rate": float(rng.uniform(*settings.recover_late_rate_range)),
        }
    elif kind == "stall":
        params = {
            "stall_start": float(rng.uniform(*settings.stall_start_range)),
            "stall_length": tail("stall_length"),
            "post_rate": float(rng.uniform(*settings.stall_post_rate_range)),
        }
    else:
        raise ValueError(kind)

    return kind, params


def _g_progress(x: np.ndarray, kind: str, params: Mapping[str, float]) -> np.ndarray:
    """Map normalized actual calendar time to normalized technical progress."""
    x_pos = np.maximum(np.asarray(x, dtype=float), 0.0)

    if kind == "on_time":
        u = x_pos
    elif kind == "minor_delay":
        u = np.maximum(0.0, x_pos - params["delay"])
    elif kind == "slow":
        u = params["rate"] * x_pos
    elif kind == "ahead":
        u = params["rate"] * x_pos
    elif kind == "recover":
        b = params["break_x"]
        r1 = params["early_rate"]
        r2 = params["late_rate"]
        u_at_b = r1 * b
        u = np.where(x_pos <= b, r1 * x_pos, u_at_b + r2 * (x_pos - b))
    elif kind == "stall":
        a = params["stall_start"]
        gap = params["stall_length"]
        r_after = params["post_rate"]
        u = np.where(
            x_pos <= a,
            x_pos,
            np.where(x_pos <= a + gap, a, a + r_after * (x_pos - a - gap)),
        )
    else:
        raise ValueError(kind)

    return np.clip(u, 0.0, 1.0)


def _g_completion_x(kind: str, params: Mapping[str, float]) -> float:
    """Return normalized elapsed time x at which g(x) first reaches 100%.

    Closed-form inverse of ``_g_progress``: ``x = 1`` means the WP finishes
    exactly on its planned duration, ``x = 1.3`` means 30% longer. Keep the two
    functions in step -- a new ``g`` kind needs a branch in both.
    """
    if kind == "on_time":
        return 1.0
    if kind == "minor_delay":
        return 1.0 + params["delay"]
    if kind in {"slow", "ahead"}:
        return 1.0 / params["rate"]
    if kind == "recover":
        b = params["break_x"]
        r1 = params["early_rate"]
        r2 = params["late_rate"]
        u_at_b = r1 * b
        if u_at_b >= 1.0:
            return 1.0 / r1
        return b + (1.0 - u_at_b) / r2
    if kind == "stall":
        a = params["stall_start"]
        gap = params["stall_length"]
        r_after = params["post_rate"]
        if a >= 1.0:
            return 1.0
        return a + gap + (1.0 - a) / r_after
    raise ValueError(kind)


def work_package_completion_month(wp: WorkPackagePlan) -> int:
    """Return the one-based accounting month in which the WP earns its final EV.

    A dependent WP uses its resolved ``actual_start``. This is what lets a late
    predecessor move downstream EV to the right instead of merely decorating
    the latent plan with a relationship that has no consequence.
    """
    # LOE earns exactly by passage of time and is intentionally excluded from
    # explicit FS logic below. Its g(t) therefore remains irrelevant to EV.
    completion_x = 1.0 if wp.evt == "loe" else _g_completion_x(wp.g_kind, wp.g_params)
    start = wp.planned_start if wp.actual_start is None else wp.actual_start

    needed = wp.duration * completion_x - COMPLETION_EPSILON
    if wp.evt == "loe" or wp.project_pace is None:
        elapsed_months = int(np.ceil(needed))
    else:
        # The first month by whose end enough working time has gone by.
        worked = np.cumsum(wp.project_pace[start:])
        elapsed_months = int(np.searchsorted(worked, needed)) + 1
        if elapsed_months > len(worked):
            # Past the end of the drawn pace every month is a full month.
            done = float(worked[-1]) if len(worked) else 0.0
            elapsed_months = len(worked) + int(np.ceil(needed - done))
    return int(start + max(1, elapsed_months))


def _evaluate_cumulative_curve(local_weights: np.ndarray, progress: np.ndarray) -> np.ndarray:
    """Evaluate a discrete planned curve at arbitrary normalized progress.

    ``local_weights`` are per-month shares; the cumulative curve is linearly
    interpolated between month boundaries, so fractional progress (as produced
    by ``g(t)``) maps to a fractional cumulative share in [0, 1].
    """
    duration = len(local_weights)
    x_grid = np.r_[0.0, np.arange(1, duration + 1) / duration]
    y_grid = np.r_[0.0, np.cumsum(local_weights)]
    return np.interp(np.clip(progress, 0.0, 1.0), x_grid, y_grid)


def make_project_pace(
    plan_months: int,
    rng: np.random.Generator,
    settings: ProjectPaceSettings = DEFAULT_SETTINGS.project_pace,
) -> np.ndarray | None:
    """Draw the project's working time per calendar month, or ``None`` when it never slows.

    Each slowdown multiplies a short run of months by one pace below 1. The
    array covers ``PACE_PLAN_MULTIPLE`` planned durations; later months count
    as full months. Drawn once per project and shared by all of its WPs, so
    its WBS elements slow down together.
    """
    if settings.events_per_year == 0.0:
        return None

    months = PACE_PLAN_MULTIPLE * plan_months
    pace = np.ones(months)
    low, high = settings.length_months_range
    for _ in range(int(rng.poisson(settings.events_per_year * months / MONTHS_PER_YEAR))):
        start = int(rng.integers(0, months))
        length = int(rng.integers(low, high + 1))
        pace[start : start + length] *= float(rng.uniform(*settings.pace_range))
    return pace


def _working_months(wp: WorkPackagePlan, report_months: int) -> np.ndarray:
    """Working time the WP has had by the end of each reported month, in full months."""
    start = wp.planned_start if wp.actual_start is None else wp.actual_start
    if wp.evt == "loe" or wp.project_pace is None:
        elapsed = np.arange(report_months, dtype=float) - start + 1
        elapsed[: min(start, report_months)] = 0.0
        return elapsed

    pace = np.ones(report_months)
    known = min(report_months, len(wp.project_pace))
    pace[:known] = wp.project_pace[:known]
    pace[:start] = 0.0
    return np.cumsum(pace)


def _standing_cost(wp: WorkPackagePlan, report_months: int) -> np.ndarray:
    """Budgeted cost of the crew kept on the WP, for every month it is open.

    The monthly rate is the standing share of the budget spread over the
    planned duration, so a WP that takes exactly its planned duration spends
    its budget, one that runs long spends more and one that finishes early
    spends less.
    """
    cost = np.zeros(report_months)
    if wp.standing_share > 0.0:
        start = wp.planned_start if wp.actual_start is None else wp.actual_start
        rate = wp.standing_share * wp.bac / wp.duration
        cost[start : work_package_completion_month(wp)] = rate
    return cost


def make_period_cost_effects(
    report_months: int,
    cfg: ScenarioConfig,
    rng: np.random.Generator,
    settings: CostSettings = DEFAULT_SETTINGS.cost,
) -> np.ndarray:
    """Create project-wide monthly multiplicative AC effects.

    Combines a linear drift (to ``1 + drift_end``), month-to-month noise, and a
    Poisson number of short cost shocks, then clips to
    ``settings.period_effect_bounds``. Defaults: 1.2% noise, 1-3 month shocks,
    bounds [0.70, 1.60].
    Drawn once per project and shared by every WBS, so cost pressure is
    correlated across the project rather than independent per WP.
    """
    drift_end = float(rng.normal(cfg.drift_mean, cfg.drift_sd))
    effects = np.linspace(1.0, 1.0 + drift_end, report_months)
    effects *= np.exp(rng.normal(0.0, settings.period_noise_sd, report_months))

    n_events = int(rng.poisson(cfg.shock_events))
    low, high = cfg.shock_range
    shock_min, shock_max = settings.shock_length_range
    for _ in range(n_events):
        start = int(rng.integers(0, report_months))
        length = int(rng.integers(shock_min, shock_max + 1))
        shock = 1.0 + float(rng.uniform(low, high))
        effects[start : min(report_months, start + length)] *= shock

    return np.clip(effects, *settings.period_effect_bounds)


def _make_rework_costs(
    wp_bac: float,
    active_months: np.ndarray,
    cfg: ScenarioConfig,
    report_months: int,
    rng: np.random.Generator,
    settings: CostSettings = DEFAULT_SETTINGS.cost,
) -> np.ndarray:
    """Occasionally add modest cost-only rework without extra earned value.

    With probability ``cfg.rework_prob`` one short cost bump (length from
    ``settings.rework_length_range``, 1-2 months by default) (a
    ``cfg.rework_range`` fraction of WP BAC) lands on a random active month.
    It adds to AC only -- EV is unchanged, which is what makes it rework.
    """
    result = np.zeros(report_months)
    if len(active_months) == 0 or rng.random() >= cfg.rework_prob:
        return result

    low, high = cfg.rework_range
    total_rework = wp_bac * float(rng.uniform(low, high))
    event_month = int(rng.choice(active_months))

    # Keep the full rework amount inside the project's natural reporting life.
    # This avoids inventing a trailing month solely because a two-month cost
    # spread happened to start in the final EV month.
    max_length = max(1, report_months - event_month)
    length_min, length_max = settings.rework_length_range
    length = min(int(rng.integers(length_min, length_max + 1)), max_length)
    spread = _normalize(rng.uniform(*settings.rework_spread_range, length))
    result[event_month : event_month + length] += total_rework * spread
    return result


def _choose_wbs_logic_type(
    rng: np.random.Generator,
    settings: LogicSettings = DEFAULT_SETTINGS.logic,
) -> str:
    """Choose a latent WBS schedule-logic archetype from configuration."""
    names = list(settings.profiles)
    weights = np.array([settings.profiles[name]["weight"] for name in names], dtype=float)
    weights /= weights.sum()
    return str(rng.choice(names, p=weights))


def _predecessor_weights(gaps: List[int], scale_months: float) -> np.ndarray:
    """Choice weights ``exp(-gap / scale)`` over candidate predecessors, summing to 1."""
    gap_arr = np.asarray(gaps, dtype=float)
    weights = np.exp(-gap_arr / scale_months)
    if weights.sum() == 0.0:
        # A tiny scale underflows every weight; measuring gaps from the
        # closest candidate keeps the same preference without underflow.
        weights = np.exp(-(gap_arr - gap_arr.min()) / scale_months)
    return weights / weights.sum()


def _assign_fs_relationships(
    work_packages: List[WorkPackagePlan],
    logic_type: str,
    rng: np.random.Generator,
    settings: LogicSettings = DEFAULT_SETTINGS.logic,
) -> None:
    """Assign simple zero-lag FS links and resolve dependency-constrained starts.

    The baseline dates are generated first. We only create an FS edge when the
    predecessor already finishes on or before the successor's planned start.
    This preserves the existing PMB instead of rescheduling it merely to force a
    network into existence. The actual schedule is then propagated through the
    selected links: a successor cannot begin before a late predecessor finishes.

    LOE WPs are excluded from the network because LOE earns by passage of time;
    treating it as discrete predecessor/successor work would create misleading
    schedule behavior.
    """
    if logic_type not in settings.profiles:
        raise ValueError(f"Unknown WBS logic type: {logic_type}")

    link_probability = float(settings.profiles[logic_type]["link_probability"])

    # Reset the mutable schedule fields so this function is deterministic when
    # called once on a newly built WBS and safe if reused during experimentation.
    for wp in work_packages:
        wp.predecessor_idx = None
        wp.actual_start = wp.planned_start

    if link_probability <= 0.0:
        return

    # Process by planned start. Any eligible predecessor must finish no later
    # than this start, so the resulting graph is acyclic by construction.
    order = sorted(
        range(len(work_packages)),
        key=lambda i: (work_packages[i].planned_start, work_packages[i].duration, i),
    )

    for succ_idx in order:
        succ = work_packages[succ_idx]
        if succ.evt == "loe" or rng.random() >= link_probability:
            continue

        candidates = []
        gaps = []
        for pred_idx in order:
            if pred_idx == succ_idx:
                continue
            pred = work_packages[pred_idx]
            if pred.evt == "loe":
                continue

            # A zero-lag FS successor starts in the month immediately after the
            # predecessor's planned work ends. With zero-based starts,
            # planned_start + duration is exactly that next-month index.
            pred_finish_boundary = pred.planned_start + pred.duration

            # Eligibility is judged on the *planned* baseline only: the edge is
            # added when the predecessor's planned finish boundary is at or
            # before the successor's planned start (gap >= 0). Such an edge
            # cannot move PV, and cannot create a cycle, because every
            # predecessor starts strictly earlier than its successor.
            if pred_finish_boundary <= succ.planned_start:
                candidates.append(pred_idx)
                gaps.append(succ.planned_start - pred_finish_boundary)

        if not candidates:
            continue

        # Prefer the closest sensible predecessor, while leaving enough
        # randomness that repeated seeds do not all produce identical chains.
        weights = _predecessor_weights(gaps, settings.predecessor_gap_scale_months)
        succ.predecessor_idx = int(rng.choice(candidates, p=weights))

    # Resolve actual starts in topological order (``order`` is sorted by planned
    # start, and every predecessor starts earlier than its successor). A
    # predecessor's own g(t) and any upstream FS delay are already reflected in
    # its completion month.
    #
    # ``work_package_completion_month`` is one-based, so it equals the
    # zero-based index of the first month *after* the predecessor finishes --
    # the earliest legal successor start. ``max`` with the planned start means
    # a successor is pushed right ONLY when its predecessor finishes later than
    # the baseline allowed; an on-time or early predecessor leaves the
    # successor on its planned start (successors never start early).
    for idx in order:
        wp = work_packages[idx]
        if wp.predecessor_idx is None:
            wp.actual_start = wp.planned_start
            continue

        pred = work_packages[wp.predecessor_idx]
        pred_finish_month = work_package_completion_month(pred)
        wp.actual_start = max(wp.planned_start, pred_finish_month)


def _validate_fs_relationships(work_packages: List[WorkPackagePlan]) -> None:
    """Internal sanity checks for the simple FS network."""
    for idx, wp in enumerate(work_packages):
        if wp.actual_start is None:
            raise AssertionError("Every WP must have a resolved actual start.")
        if wp.predecessor_idx is None:
            continue
        if wp.predecessor_idx == idx:
            raise AssertionError("A WP cannot be its own predecessor.")

        pred = work_packages[wp.predecessor_idx]
        if pred.planned_start + pred.duration > wp.planned_start:
            raise AssertionError("FS predecessor violates the planned baseline order.")
        if wp.actual_start < work_package_completion_month(pred):
            raise AssertionError("FS successor starts before actual predecessor completion.")


def assign_standing_shares(
    plans: List[WbsPlan],
    rng: np.random.Generator,
    settings: CostSettings = DEFAULT_SETTINGS.cost,
) -> None:
    """Draw each WP's standing share. LOE keeps none: it is time-phased already."""
    if settings.standing_share_range[1] == 0.0:
        return
    for plan in plans:
        for wp in plan.work_packages:
            share = float(rng.uniform(*settings.standing_share_range))
            wp.standing_share = 0.0 if wp.evt == "loe" else share


def link_across_wbs(
    plans: List[WbsPlan],
    rng: np.random.Generator,
    settings: LogicSettings = DEFAULT_SETTINGS.logic,
) -> None:
    """Add zero-lag FS links between WPs of different WBS elements.

    The rules are those of ``_assign_fs_relationships``: LOE takes no part, a
    predecessor's planned finish must allow the successor's planned start, and
    closer predecessors are preferred. The baseline therefore never moves and
    no cycle can form. Call ``resolve_project_schedule`` afterwards.
    """
    probability = settings.cross_wbs_link_probability
    if probability == 0.0:
        return

    discrete = [
        ((w, i), wp)
        for w, plan in enumerate(plans)
        for i, wp in enumerate(plan.work_packages)
        if wp.evt != "loe"
    ]
    for (wbs_idx, _), succ in discrete:
        if rng.random() >= probability:
            continue
        eligible = [
            (key, succ.planned_start - (pred.planned_start + pred.duration))
            for key, pred in discrete
            if key[0] != wbs_idx and pred.planned_start + pred.duration <= succ.planned_start
        ]
        if eligible:
            weights = _predecessor_weights(
                [gap for _, gap in eligible], settings.predecessor_gap_scale_months
            )
            succ.cross_predecessor = eligible[int(rng.choice(len(eligible), p=weights))][0]


def resolve_project_schedule(plans: List[WbsPlan], project_pace: np.ndarray | None = None) -> None:
    """Set every WP's actual start from all of its predecessors and the project's pace.

    A WP starts on its planned date or in the month after its last predecessor
    finishes, whichever is later. Every predecessor is planned to start before
    its successor, so one pass in planned-start order is enough.
    """
    work_packages = [(plan, wp) for plan in plans for wp in plan.work_packages]
    for _, wp in work_packages:
        wp.project_pace = project_pace

    for plan, wp in sorted(work_packages, key=lambda pair: pair[1].planned_start):
        predecessors = []
        if wp.predecessor_idx is not None:
            predecessors.append(plan.work_packages[wp.predecessor_idx])
        if wp.cross_predecessor is not None:
            wbs_idx, wp_idx = wp.cross_predecessor
            predecessors.append(plans[wbs_idx].work_packages[wp_idx])
        finishes = [work_package_completion_month(pred) for pred in predecessors]
        wp.actual_start = max([wp.planned_start, *finishes])


def build_wbs_plan(
    wbs_bac: float,
    wbs_start: int,
    wbs_end: int,
    mean_wbs_bac: float,
    cfg: ScenarioConfig,
    rng: np.random.Generator,
    settings: GeneratorSettings = DEFAULT_SETTINGS,
) -> WbsPlan:
    """Generate latent WPs and their schedule/cost parameters for one WBS.

    Parameters
    ----------
    wbs_bac
        Budget for this WBS element.
    wbs_start, wbs_end
        Zero-based inclusive planned window from ``make_wbs_windows``.
    mean_wbs_bac
        Project BAC / n_wbs; used to scale the WP count so larger WBS elements
        get more work packages (5-20 by default).
    cfg, rng
        Scenario assumptions and the shared random generator.
    settings
        Engine settings; ``config.DEFAULT_SETTINGS`` by default.

    Returns
    -------
    WbsPlan
        WPs with planned dates, EVT, g(t), cost factor, and resolved FS links.
        The FS network is validated before returning.
    """
    wp_settings = settings.work_packages
    wbs_span = wbs_end - wbs_start + 1
    size_ratio = wbs_bac / mean_wbs_bac
    expected_wps = wp_settings.count_base + wp_settings.count_scale * np.sqrt(
        max(size_ratio, wp_settings.min_size_ratio)
    )
    n_wps = int(
        np.clip(
            round(expected_wps + rng.normal(0, wp_settings.count_noise_sd)),
            *wp_settings.count_range,
        )
    )

    wp_bacs = wbs_bac * rng.dirichlet(np.full(n_wps, wp_settings.bac_concentration))
    jitter_months = wp_settings.start_jitter_months
    anchors = np.linspace(wbs_start, wbs_end, n_wps)
    work_packages: List[WorkPackagePlan] = []

    for wp_idx, wp_bac in enumerate(wp_bacs):
        duration = int(rng.choice(wp_settings.duration_months, p=wp_settings.duration_probs))
        duration = min(duration, max(1, wbs_span))

        jitter = int(rng.integers(-jitter_months, jitter_months + 1))
        planned_start = int(round(anchors[wp_idx])) - duration // 2 + jitter
        planned_start = int(
            np.clip(planned_start, wbs_start, max(wbs_start, wbs_end - duration + 1))
        )

        evt = _choose_evt(duration, rng, settings.evt)
        profile = str(rng.choice(SPREAD_PROFILES))
        resource_weights = _spread_weights(duration, profile, rng, settings.spread)
        pv_weights = _planned_pv_weights(duration, evt, resource_weights, rng, settings.evt)
        g_kind, g_params = _choose_g_profile(cfg, rng, settings.time_warp)
        cost_factor = float(
            np.clip(rng.normal(cfg.cost_mean, cfg.cost_sd), *wp_settings.cost_factor_bounds)
        )

        work_packages.append(
            WorkPackagePlan(
                bac=float(wp_bac),
                planned_start=planned_start,
                duration=duration,
                evt=evt,
                resource_weights=resource_weights,
                pv_weights=pv_weights,
                g_kind=g_kind,
                g_params=g_params,
                cost_factor=cost_factor,
            )
        )

    logic_type = _choose_wbs_logic_type(rng, settings.logic)
    _assign_fs_relationships(work_packages, logic_type, rng, settings.logic)
    _validate_fs_relationships(work_packages)

    return WbsPlan(
        bac=float(wbs_bac),
        logic_type=logic_type,
        work_packages=work_packages,
    )


def _simulate_work_package(
    wp: WorkPackagePlan,
    report_months: int,
    cfg: ScenarioConfig,
    project_period_cost_effect: np.ndarray,
    rng: np.random.Generator,
    settings: CostSettings = DEFAULT_SETTINGS.cost,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one pre-built latent WP and return incremental monthly PV, EV, and AC.

    PV follows the planned dates; EV follows ``g(t)`` from the (possibly
    FS-delayed) actual start; AC follows the *resource* curve at actual
    progress, scaled by the WP cost factor, the project-wide period effect, an
    expediting premium on faster-than-planned months, WP-month noise (1% by
    default), and any rework.
    All three arrays have length ``report_months``.
    """
    report_index = np.arange(report_months)

    # Planned progress remains tied to the PMB dates. Actual progress uses the
    # dependency-constrained start, so predecessor slippage can propagate into
    # downstream EV and resource consumption without moving PV.
    planned_x = (report_index - wp.planned_start + 1) / wp.duration
    planned_x[report_index < wp.planned_start] = 0.0

    actual_x = _working_months(wp, report_months) / wp.duration

    actual_progress = _g_progress(actual_x, wp.g_kind, wp.g_params)
    planned_progress = np.clip(planned_x, 0.0, 1.0)

    pv_cum_frac = _evaluate_cumulative_curve(wp.pv_weights, planned_progress)
    ev_cum_frac = (
        pv_cum_frac.copy()
        if wp.evt == "loe"
        else _evaluate_cumulative_curve(wp.pv_weights, actual_progress)
    )
    resource_cum_frac = _evaluate_cumulative_curve(wp.resource_weights, actual_progress)

    pv_period = np.diff(np.r_[0.0, wp.bac * pv_cum_frac])
    ev_period = np.diff(np.r_[0.0, wp.bac * ev_cum_frac])
    resource_period_budget = np.diff(np.r_[0.0, wp.bac * resource_cum_frac])

    # Faster-than-planned technical progress can carry an overtime/expediting premium.
    progress_incr = np.diff(np.r_[0.0, actual_progress])
    relative_speed = progress_incr * wp.duration
    recovery_multiplier = 1.0 + cfg.recovery_premium * np.maximum(relative_speed - 1.0, 0.0)
    wp_month_noise = np.exp(rng.normal(0.0, settings.wp_month_noise_sd, report_months))

    # The expediting premium applies to work done, not to the standing crew.
    work_driven = (1.0 - wp.standing_share) * resource_period_budget * recovery_multiplier
    ac_period = (
        (work_driven + _standing_cost(wp, report_months))
        * wp.cost_factor
        * project_period_cost_effect
        * wp_month_noise
    )

    active_threshold = max(ACTIVE_ABS_THRESHOLD, wp.bac * ACTIVE_BAC_SHARE_THRESHOLD)
    active_months = np.flatnonzero(resource_period_budget > active_threshold)
    ac_period += _make_rework_costs(wp.bac, active_months, cfg, report_months, rng, settings)

    # Floating-point interpolation can create microscopic negatives at boundaries.
    return (
        np.maximum(pv_period, 0.0),
        np.maximum(ev_period, 0.0),
        np.maximum(ac_period, 0.0),
    )


def simulate_wbs(
    plan: WbsPlan,
    report_months: int,
    cfg: ScenarioConfig,
    project_period_cost_effect: np.ndarray,
    rng: np.random.Generator,
    settings: GeneratorSettings = DEFAULT_SETTINGS,
) -> WbsSimulation:
    """Simulate a pre-built WBS plan and return only WBS-level monthly totals.

    Sums the incremental PV/EV/AC of every WP in the plan; the WP detail is
    discarded here, which is how the latent structure stays out of the public
    output.
    """
    pv = np.zeros(report_months)
    ev = np.zeros(report_months)
    ac = np.zeros(report_months)

    for wp in plan.work_packages:
        wp_pv, wp_ev, wp_ac = _simulate_work_package(
            wp=wp,
            report_months=report_months,
            cfg=cfg,
            project_period_cost_effect=project_period_cost_effect,
            rng=rng,
            settings=settings.cost,
        )
        pv += wp_pv
        ev += wp_ev
        ac += wp_ac

    return WbsSimulation(pv=pv, ev=ev, ac=ac)
