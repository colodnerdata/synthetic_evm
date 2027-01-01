"""Public portfolio generator and the native-format output contract.

The output follows the shape of a real EVM submission plus its schedule logic:

``projects``
    One row per project: scenario, seed, BAC, planned duration, start date and
    the schema version.
``wbs``
    One row per WBS element at every level. Ids are dotted (``1``, ``1.2``,
    ``1.2.3``), so the tree is read from the id; ``parent_wbs_id``, ``level``
    and ``is_leaf`` spell it out.
``reports``
    One row per WBS element (every level) and monthly period, with
    current-period (``PV_cur``, ``EV_cur``, ``AC_cur``) and cumulative
    (``PV_cum``, ``EV_cum``, ``AC_cum``) values.
``activities``
    The baseline schedule: one row per activity with its leaf WBS element,
    planned start and finish periods and earned-value technique.
``dependencies``
    Baseline logic between activities: predecessor, successor, relationship
    type and lag.

Only the leaf elements are simulated; parents are roll-ups. How the work was
actually executed (time warps, cost factors, rework) stays private to the
engine.
"""

from __future__ import annotations

import zlib
from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_N_WBS,
    DEFAULT_PLAN_MONTHS,
    DEFAULT_SEED,
    DEFAULT_SETTINGS,
    DEFAULT_START_DATE,
    DEFAULT_TOTAL_BAC,
    PARTITION_METHODS,
    SCENARIOS,
    GeneratorSettings,
)
from .engine import (
    assign_standing_shares,
    build_wbs_plan,
    link_across_wbs,
    make_period_cost_effects,
    make_project_pace,
    make_wbs_windows,
    partition_bac,
    resolve_project_schedule,
    simulate_wbs,
)
from .native import (
    AMOUNT_COLUMNS,
    CUMULATIVE_SUFFIX,
    CURRENT_SUFFIX,
    build_leaf_ids,
    build_report_rows,
    build_wbs_table,
    leaf_periods,
    level_of,
    parent_of,
    period_end_dates,
)

# Version of the table layout below. Bump it whenever a column or table changes.
SCHEMA_VERSION = "0.2.0"

PUBLIC_TABLES = ("projects", "wbs", "reports", "activities", "dependencies")

# Money is reported to the cent.
CENT_DECIMALS = 2
# A reconciliation residual smaller than half a cent needs no correction.
HALF_CENT = 0.005
CENT = 0.01
# Tolerance, in currency units, for the validator's zero and sign checks.
VALIDATION_TOLERANCE = 0.001
# Extra keys mixed into a scenario's seed, one per random stream. Each optional
# mechanism draws from its own stream, so switching one on moves no other draw.
MAIN_STREAM_KEY = 0
TREE_STREAM_KEY = 1
PACE_STREAM_KEY = 2
STANDING_STREAM_KEY = 3
CROSS_LINK_STREAM_KEY = 4
# Only relationship type and lag the engine's schedule logic produces today.
FINISH_TO_START = "FS"


def _scenario_rng(
    seed: int, scenario_name: str, stream: int = MAIN_STREAM_KEY, replicate: int = 0
) -> np.random.Generator:
    """Create stable per-scenario randomness from the portfolio seed.

    Tying a child RNG to the scenario name means other scenarios never change
    this scenario's random stream. Its position still matters: ``project_id``
    and the BAC-partition style are both assigned by position (see
    ``generate_portfolio``), so moving a scenario changes its numbers.

    ``stream`` separates the mechanisms of one project and ``replicate`` the
    projects of one scenario. Trailing zeros are left out of the key, so the
    first project of a scenario does not depend on how many follow it.
    """
    key = [int(seed), int(zlib.crc32(scenario_name.encode("utf-8")))]
    if stream or replicate:
        key.append(int(stream))
    if replicate:
        key.append(int(replicate))
    return np.random.default_rng(np.random.SeedSequence(key))


def _to_cents(values: np.ndarray) -> np.ndarray:
    """Whole-cent integers from amounts already rounded to cents."""
    return np.round(np.asarray(values, dtype=float) * 100).astype(np.int64)


def _round_partition_to_cents(values: np.ndarray, total: float) -> np.ndarray:
    """Round a BAC partition to cents while preserving the exact rounded total."""
    rounded = np.round(np.asarray(values, dtype=float), CENT_DECIMALS)
    correction = round(float(total), CENT_DECIMALS) - round(float(rounded.sum()), CENT_DECIMALS)
    rounded[-1] = round(float(rounded[-1] + correction), CENT_DECIMALS)
    return rounded


def _round_series_to_target(
    values: np.ndarray,
    target: float,
    last_allowed: int | None = None,
    keep_last: bool = False,
) -> np.ndarray:
    """Round incremental dollars to cents and reconcile the resulting sum.

    The residual goes on the last non-zero period. When that would take the
    period below zero, the residual is spread backwards instead, a cent at a
    time, leaving every period that had value with at least one cent where the
    total allows it and letting earlier periods reach zero where it does not.
    Any series that the one-period rule already handles comes out unchanged.

    Parameters
    ----------
    values : numpy.ndarray
        Incremental amounts in dollars.
    target : float
        Total the rounded series must reach.
    last_allowed : int, optional
        Last zero-based period that may take the residual.
    keep_last : bool
        Give the last period with a positive raw amount at least one cent, so
        a history that ends in that period still shows value there.

    Returns
    -------
    numpy.ndarray
        Amounts rounded to cents that sum to ``target`` rounded to cents.
    """
    raw = np.asarray(values, dtype=float)
    rounded = np.round(raw, CENT_DECIMALS)
    if keep_last:
        positive = np.flatnonzero(raw > 0.0)
        if len(positive) and rounded[positive[-1]] < CENT:
            rounded[positive[-1]] = CENT
    correction = round(float(target), CENT_DECIMALS) - round(float(rounded.sum()), CENT_DECIMALS)
    if abs(correction) < HALF_CENT:
        return rounded

    if last_allowed is None:
        candidates = np.flatnonzero(np.abs(rounded) > 0)
    else:
        candidates = np.flatnonzero(np.abs(rounded[: last_allowed + 1]) > 0)

    idx = int(candidates[-1]) if len(candidates) else (
        last_allowed if last_allowed is not None else len(rounded) - 1
    )
    moved = round(float(rounded[idx] + correction), CENT_DECIMALS)
    floor = CENT if keep_last and len(candidates) else 0.0
    if moved >= floor - HALF_CENT or not len(candidates):
        rounded[idx] = moved
        return rounded
    return _spread_negative_residual(rounded, candidates, correction, keep_last=keep_last)


def _spread_negative_residual(
    rounded: np.ndarray,
    candidates: np.ndarray,
    correction: float,
    keep_last: bool = False,
) -> np.ndarray:
    """Take a negative residual from the latest periods first, in whole cents.

    A first pass leaves a cent in every period that had value. If that is not
    enough, a second pass lets those periods fall to zero, except the last one
    when ``keep_last`` asks for it to keep its cent. Working in whole cents
    keeps the total exact.
    """
    cents = _to_cents(rounded)
    owed = -int(round(correction * 100))
    for floor in (1, 0):
        for i in candidates[::-1]:
            keep = 1 if keep_last and i == candidates[-1] else floor
            take = min(owed, int(cents[i]) - keep)
            if take > 0:
                cents[i] -= take
                owed -= take
            if owed == 0:
                return cents / 100.0
    raise ValueError(
        "Cannot reconcile the series to its target without a negative period."
    )


def generate_portfolio(
    seed: int = DEFAULT_SEED,
    scenarios: Iterable[str] | None = None,
    total_bac: float = DEFAULT_TOTAL_BAC,
    plan_months: int = DEFAULT_PLAN_MONTHS,
    n_wbs: int = DEFAULT_N_WBS,
    settings: GeneratorSettings = DEFAULT_SETTINGS,
    start_date: str = DEFAULT_START_DATE,
    projects_per_scenario: int = 1,
) -> Dict[str, pd.DataFrame]:
    """Generate native-format synthetic EVM reports with their baseline schedule.

    Parameters
    ----------
    seed : int
        Master random seed. Change it to produce a new portfolio.
    scenarios : iterable of str, optional
        Scenario names to generate, ``projects_per_scenario`` projects each. Defaults to every
        configured scenario; when given, it must name at least one.
    total_bac : float
        BAC of *each* project. Default is $100M.
    plan_months : int
        Baseline duration in monthly periods. Default is 60.
    n_wbs : int
        Number of simulated (leaf) WBS elements per project. Default is 10.
    settings : GeneratorSettings
        Engine settings. The default, ``config.DEFAULT_SETTINGS``, reproduces
        the committed sample; see ``config.load_settings`` to read overrides
        from TOML.
    start_date : str
        ISO date in the month of each project's first period. Default
        ``config.DEFAULT_START_DATE``.
    projects_per_scenario : int
        Independent projects drawn from each scenario. Default is 1. The first
        project of every scenario comes first, then the second of each, so
        raising the number only adds projects after the existing ones.

    Returns
    -------
    dict of str to pandas.DataFrame
        ``projects``: project_id, scenario, seed, wbs_partition, BAC,
        planned_duration_months, start_date, schema_version

        ``wbs``: project_id, wbs_id, parent_wbs_id, level, is_leaf, BAC

        ``reports``: project_id, wbs_id, period, period_end, PV_cur, EV_cur,
        AC_cur, PV_cum, EV_cum, AC_cum

        ``activities``: project_id, activity_id, wbs_id,
        planned_start_period, planned_finish_period, evt

        ``dependencies``: project_id, predecessor_id, successor_id,
        relationship, lag_periods

    Raises
    ------
    ValueError
        If ``plan_months``, ``n_wbs`` or ``projects_per_scenario`` is less than 1, if ``scenarios`` is
        given but empty, or if it names a scenario that is not configured.

    Notes
    -----
    There is no reporting-horizon input. The engine first builds all latent
    work packages and their schedule behavior, finds the period in which the
    final EV will be earned, and then reports through
    ``max(planned_duration_months, final_EV_period)``. Every history is
    therefore complete: each leaf earns its full BAC by the last period.
    """
    if plan_months < 1:
        raise ValueError("plan_months must be positive")
    if n_wbs < 1:
        raise ValueError("n_wbs must be positive")
    if projects_per_scenario < 1:
        raise ValueError("projects_per_scenario must be positive")

    scenario_names = list(SCENARIOS) if scenarios is None else list(scenarios)
    if not scenario_names:
        raise ValueError(
            "scenarios must name at least one scenario; omit it to generate all configured scenarios"
        )
    unknown = [name for name in scenario_names if name not in SCENARIOS]
    if unknown:
        raise ValueError(f"Unknown scenarios: {unknown}")
    pd.Timestamp(start_date)  # raises ValueError for a date pandas cannot read

    project_rows = []
    wbs_frames = []
    report_frames = []
    activity_rows = []
    dependency_rows = []

    runs = [(rep, name) for rep in range(projects_per_scenario) for name in scenario_names]
    for p_idx, (replicate, scenario_name) in enumerate(runs, start=1):

        def stream(key: int) -> np.random.Generator:
            return _scenario_rng(seed, scenario_name, key, replicate)

        rng = stream(MAIN_STREAM_KEY)
        cfg = SCENARIOS[scenario_name]
        project_id = f"P{p_idx:03d}"

        # Cycle the named partition schemes so a default portfolio demonstrates
        # all of them rather than trusting randomness to be pedagogically useful.
        # The style follows the scenario's position in the run, not its name, and
        # moves on by one for each further project of the same scenario.
        position = (p_idx - 1) % len(scenario_names)
        partition_method = PARTITION_METHODS[(position + replicate) % len(PARTITION_METHODS)]
        raw_wbs_bacs = partition_bac(total_bac, n_wbs, partition_method, rng, settings.partition)
        wbs_bacs = _round_partition_to_cents(raw_wbs_bacs, total_bac)
        wbs_windows = make_wbs_windows(n_wbs, plan_months, rng, settings.wbs_windows)
        mean_wbs_bac = total_bac / n_wbs

        # Phase 1: create the latent WP structures. Because each WP's g(t) is now
        # known, the project reporting life can be derived rather than guessed.
        wbs_plans = []
        for w_idx, wbs_bac in enumerate(wbs_bacs):
            wbs_start, wbs_end = wbs_windows[w_idx]
            wbs_plans.append(
                build_wbs_plan(
                    wbs_bac=float(wbs_bac),
                    wbs_start=wbs_start,
                    wbs_end=wbs_end,
                    mean_wbs_bac=mean_wbs_bac,
                    cfg=cfg,
                    rng=rng,
                    settings=settings,
                )
            )

        assign_standing_shares(wbs_plans, stream(STANDING_STREAM_KEY), settings.cost)
        link_across_wbs(wbs_plans, stream(CROSS_LINK_STREAM_KEY), settings.logic)
        project_pace = make_project_pace(
            plan_months, stream(PACE_STREAM_KEY), settings.project_pace
        )
        resolve_project_schedule(wbs_plans, project_pace)

        final_ev_month = max(plan.ev_completion_month for plan in wbs_plans)
        report_months = max(int(plan_months), int(final_ev_month))
        project_period_cost_effect = make_period_cost_effects(
            report_months, cfg, rng, settings.cost
        )
        leaf_ids = build_leaf_ids(n_wbs, stream(TREE_STREAM_KEY), settings.wbs_tree)

        project_rows.append(
            {
                "project_id": project_id,
                "scenario": scenario_name,
                "seed": int(seed),
                "wbs_partition": partition_method,
                "BAC": round(float(total_bac), CENT_DECIMALS),
                "planned_duration_months": int(plan_months),
                "start_date": str(pd.Timestamp(start_date).date()),
                "schema_version": SCHEMA_VERSION,
            }
        )

        # Phase 2: simulate the already-defined WPs only through the natural
        # project reporting horizon and keep their leaf-level aggregation.
        leaf_cents = {}
        leaf_bac_cents = {}
        raw_ev = {}
        leaf_bac = {}
        activity_number = 0
        activity_ids = []
        for wbs_id, wbs_bac, plan in zip(leaf_ids, wbs_bacs, wbs_plans):
            sim = simulate_wbs(
                plan=plan,
                report_months=report_months,
                cfg=cfg,
                project_period_cost_effect=project_period_cost_effect,
                rng=rng,
                settings=settings,
            )

            # PV reconciles to WBS BAC and any penny correction stays within PMB.
            pv = _round_series_to_target(sim.pv, float(wbs_bac), last_allowed=plan_months - 1)

            # The dynamic horizon guarantees the WBS has finished earning value,
            # so EV also reconciles to BAC instead of being arbitrarily truncated.
            ev = _round_series_to_target(sim.ev, float(wbs_bac))
            raw_ev[wbs_id] = sim.ev
            leaf_bac[wbs_id] = float(wbs_bac)
            ac = np.round(sim.ac, CENT_DECIMALS)
            leaf_cents[wbs_id] = {
                "PV": _to_cents(pv),
                "EV": _to_cents(ev),
                "AC": _to_cents(ac),
            }
            leaf_bac_cents[wbs_id] = int(_to_cents([wbs_bac])[0])

            # The baseline schedule: each latent WP is one activity. Execution
            # stays latent.
            activity_ids.append([])
            for wp in plan.work_packages:
                activity_number += 1
                activity_ids[-1].append(f"A{activity_number:04d}")
                activity_rows.append(
                    {
                        "project_id": project_id,
                        "activity_id": activity_ids[-1][-1],
                        "wbs_id": wbs_id,
                        "planned_start_period": wp.planned_start + 1,
                        "planned_finish_period": wp.planned_start + wp.duration,
                        "evt": wp.evt,
                    }
                )

        # A project that runs past its baseline ends in the month its last value
        # is earned. If rounding left every leaf with 0.00 EV that month, give
        # the leaf that earns the most then its last cent back.
        if report_months > plan_months and not any(
            cents["EV"][-1] for cents in leaf_cents.values()
        ):
            last_leaf = max(raw_ev, key=lambda leaf: float(raw_ev[leaf][-1]))
            ev = _round_series_to_target(
                raw_ev[last_leaf], leaf_bac[last_leaf], keep_last=True
            )
            leaf_cents[last_leaf]["EV"] = _to_cents(ev)

        # Each FS predecessor, in the same WBS element or another, is one dependency.
        for w_idx, plan in enumerate(wbs_plans):
            for wp, successor_id in zip(plan.work_packages, activity_ids[w_idx]):
                predecessors = []
                if wp.predecessor_idx is not None:
                    predecessors.append((w_idx, wp.predecessor_idx))
                if wp.cross_predecessor is not None:
                    predecessors.append(wp.cross_predecessor)
                for pred_wbs, pred_wp in predecessors:
                    dependency_rows.append(
                        {
                            "project_id": project_id,
                            "predecessor_id": activity_ids[pred_wbs][pred_wp],
                            "successor_id": successor_id,
                            "relationship": FINISH_TO_START,
                            "lag_periods": 0,
                        }
                    )

        wbs_frames.append(build_wbs_table(project_id, leaf_bac_cents))
        report_frames.append(
            build_report_rows(
                project_id, leaf_cents, period_end_dates(start_date, report_months)
            )
        )

    data = {
        "projects": pd.DataFrame(project_rows),
        "wbs": pd.concat(wbs_frames, ignore_index=True),
        "reports": pd.concat(report_frames, ignore_index=True),
        "activities": pd.DataFrame(activity_rows),
        "dependencies": pd.DataFrame(
            dependency_rows,
            columns=[
                "project_id",
                "predecessor_id",
                "successor_id",
                "relationship",
                "lag_periods",
            ],
        ),
    }
    validate_portfolio(data)
    return data


def _fail(message: str) -> None:
    raise AssertionError(message)


def validate_portfolio(data: Mapping[str, pd.DataFrame]) -> None:
    """Check a portfolio against the output contract.

    Structural rules (keys, the WBS tree, roll-ups, cumulative values,
    activity and dependency references) hold for any native-format data.
    The synthetic-only rules on leaf elements (PV and EV each total BAC, PV
    stops at the planned finish, no trailing periods) hold because every
    synthetic history runs to completion; real in-progress data would break
    them by design.

    Parameters
    ----------
    data : Mapping
        Tables keyed by name, as ``generate_portfolio`` returns them.

    Raises
    ------
    AssertionError
        On the first broken rule; the message names it.
    """
    missing = [name for name in PUBLIC_TABLES if name not in data]
    if missing:
        _fail(f"Missing public tables: {missing}")

    projects = data["projects"]
    wbs = data["wbs"]
    reports = data["reports"]
    activities = data["activities"]
    dependencies = data["dependencies"]

    if projects["project_id"].duplicated().any():
        _fail("project_id must be unique in projects.")
    if wbs.duplicated(["project_id", "wbs_id"]).any():
        _fail("project_id/wbs_id must be unique in wbs.")
    if reports.duplicated(["project_id", "wbs_id", "period"]).any():
        _fail("project_id/wbs_id/period must be unique in reports.")
    if activities.duplicated(["project_id", "activity_id"]).any():
        _fail("project_id/activity_id must be unique in activities.")
    # Checked before the leaf rules, which look periods up by whole number.
    period = pd.to_numeric(reports["period"], errors="coerce")
    if period.isna().any() or (period != period.round()).any():
        _fail("Report periods must be whole numbers.")

    _validate_tree(projects, wbs)
    _validate_leaves(projects, wbs, leaf_periods(data))
    _validate_rollups(wbs, reports)
    _validate_period_ends(projects, reports)
    _validate_schedule(projects, wbs, activities, dependencies)


def _validate_period_ends(projects: pd.DataFrame, reports: pd.DataFrame) -> None:
    """Each row's ``period_end`` is the last day of its period, counted from ``start_date``."""
    start_dates = projects.set_index("project_id")["start_date"]
    for project_id, rows in reports.groupby("project_id"):
        ends = period_end_dates(str(start_dates[project_id]), int(rows["period"].max()))
        expected = [ends[int(period) - 1] for period in rows["period"]]
        if rows["period_end"].astype(str).tolist() != expected:
            _fail(f"{project_id}: period_end does not match start_date and period.")


def _validate_tree(projects: pd.DataFrame, wbs: pd.DataFrame) -> None:
    """The dotted ids form one tree per project, and BAC rolls up to the project."""
    for project_id, rows in wbs.groupby("project_id"):
        ids = set(rows["wbs_id"])
        roots = [i for i in ids if parent_of(i) is None]
        if len(roots) != 1:
            _fail(
                f"{project_id}: the WBS must have exactly one root, found {sorted(roots)}."
            )
        parents = {i: parent_of(i) for i in ids}
        if any(p is not None and p not in ids for p in parents.values()):
            _fail(
                f"{project_id}: a WBS element's parent (from its dotted id) is missing."
            )
        stated = rows.set_index("wbs_id")
        derived_parent = pd.Series(parents).reindex(stated.index)
        if (
            not stated["parent_wbs_id"]
            .fillna("")
            .astype(str)
            .equals(derived_parent.fillna("").astype(str))
        ):
            _fail(f"{project_id}: parent_wbs_id disagrees with the dotted wbs_id.")
        if (
            not stated["level"]
            .astype(int)
            .equals(stated.index.to_series().map(level_of))
        ):
            _fail(f"{project_id}: level disagrees with the dotted wbs_id.")
        has_children = stated.index.isin([p for p in parents.values() if p is not None])
        if not np.array_equal(stated["is_leaf"].astype(bool).to_numpy(), ~has_children):
            _fail(
                f"{project_id}: is_leaf must be true exactly for elements with no children."
            )

        cents = (stated["BAC"] * 100).round().astype("int64")
        child_sum = cents.groupby(derived_parent.dropna()).sum()
        if not child_sum.equals(cents.loc[child_sum.index]):
            _fail(
                f"{project_id}: a parent's BAC does not equal the sum of its children's."
            )

    root_bac = (
        wbs[wbs["parent_wbs_id"].isna()]
        .set_index("project_id")["BAC"]
        .round(CENT_DECIMALS)
    )
    project_bac = projects.set_index("project_id")["BAC"].round(CENT_DECIMALS)
    if not root_bac.sort_index().equals(project_bac.sort_index()):
        _fail("WBS BAC does not reconcile to project BAC.")


def _validate_leaves(
    projects: pd.DataFrame, wbs: pd.DataFrame, leaves: pd.DataFrame
) -> None:
    """Synthetic-only rules on the simulated leaf elements."""
    project_horizon = leaves.groupby("project_id")["period"].max().astype(int).to_dict()
    for project_id in projects["project_id"]:
        if project_id not in project_horizon:
            _fail(f"{project_id}: has no report rows for its leaf elements.")

    # Within a project every leaf has one row for every period from 1 to the horizon.
    grouped = leaves.groupby(["project_id", "wbs_id"])["period"]
    counts, first, last = grouped.size(), grouped.min(), grouped.max()
    for (project_id, wbs_id), count in counts.items():
        horizon = int(project_horizon[project_id])
        if (
            int(count) != horizon
            or int(first[(project_id, wbs_id)]) != 1
            or int(last[(project_id, wbs_id)]) != horizon
        ):
            _fail("Reports are not rectangular within each project.")

    # Planned value must reconcile to leaf BAC and stop after the planned finish.
    leaf_bac = (
        wbs[wbs["is_leaf"].astype(bool)]
        .set_index(["project_id", "wbs_id"])["BAC"]
        .round(CENT_DECIMALS)
    )
    pv_sum = leaves.groupby(["project_id", "wbs_id"])["PV"].sum().round(CENT_DECIMALS)
    if not pv_sum.equals(leaf_bac.loc[pv_sum.index]):
        _fail("Incremental PV does not reconcile to WBS BAC.")

    plan_months = projects.set_index("project_id")["planned_duration_months"].to_dict()
    for project_id, finish_period in plan_months.items():
        horizon = project_horizon[project_id]
        if horizon < int(finish_period):
            _fail("Dynamic reporting horizon ends before the planned duration.")
        late_pv = leaves.loc[
            (leaves["project_id"] == project_id)
            & (leaves["period"] > int(finish_period)),
            "PV",
        ]
        if not np.allclose(
            late_pv.to_numpy(), 0.0, rtol=0.0, atol=VALIDATION_TOLERANCE
        ):
            _fail("PV exists after the planned project duration.")

    if (leaves[list(AMOUNT_COLUMNS)] < -VALIDATION_TOLERANCE).any().any():
        _fail("PV, EV, and AC must be non-negative.")

    # Dynamic reporting means every leaf is complete by its project's final row.
    ev_sum = leaves.groupby(["project_id", "wbs_id"])["EV"].sum().round(CENT_DECIMALS)
    if not ev_sum.equals(leaf_bac.loc[ev_sum.index]):
        _fail("EV does not reconcile to WBS BAC at the dynamic horizon.")

    # No arbitrary trailing periods: a project that runs past its baseline must
    # earn value in its last reported period.
    project_ev = leaves.groupby(["project_id", "period"])["EV"].sum()
    for project_id, horizon in project_horizon.items():
        if horizon > int(plan_months[project_id]):
            if float(project_ev.loc[(project_id, horizon)]) <= 0.0:
                _fail("Delayed project has trailing months after final EV.")


def _validate_rollups(wbs: pd.DataFrame, reports: pd.DataFrame) -> None:
    """Every element reports every period; parents and cumulative values add up to the cent."""
    elements = wbs.set_index(["project_id", "wbs_id"]).index
    reported = pd.MultiIndex.from_frame(
        reports[["project_id", "wbs_id"]].drop_duplicates()
    )
    if not elements.sort_values().equals(reported.sort_values()):
        _fail("Reports must cover exactly the elements in the wbs table.")
    # Periods are whole (checked up front) and keys are unique, so a count of
    # horizon rows running from 1 to horizon is exactly the periods 1..horizon.
    periods = reports.groupby(["project_id", "wbs_id"])["period"]
    horizon = reports.groupby("project_id")["period"].max()
    expected = horizon.reindex(periods.size().index.get_level_values("project_id")).to_numpy()
    if not (
        np.array_equal(periods.size().to_numpy(), expected)
        and (periods.min().to_numpy() == 1).all()
        and np.array_equal(periods.max().to_numpy(), expected)
    ):
        _fail("Reports are not rectangular within each project.")

    ordered = reports.sort_values(["project_id", "wbs_id", "period"])
    key = ["project_id", "wbs_id"]
    for column in AMOUNT_COLUMNS:
        current = (ordered[column + CURRENT_SUFFIX] * 100).round().astype("int64")
        cumulative = (ordered[column + CUMULATIVE_SUFFIX] * 100).round().astype("int64")
        running = current.groupby([ordered[k] for k in key]).cumsum()
        if not running.equals(cumulative):
            _fail(
                f"{column}{CUMULATIVE_SUFFIX} is not the running sum of {column}{CURRENT_SUFFIX}."
            )

        with_parent = ordered.assign(
            parent=ordered["wbs_id"].map(parent_of), cents=current.to_numpy()
        )
        child_sum = (
            with_parent.dropna(subset=["parent"])
            .groupby(["project_id", "parent", "period"])["cents"]
            .sum()
        )
        own = with_parent.set_index(["project_id", "wbs_id", "period"])["cents"]
        if not child_sum.equals(
            own.loc[child_sum.index].rename(None).rename_axis(child_sum.index.names)
        ):
            _fail(
                f"A parent's {column}{CURRENT_SUFFIX} does not equal the sum of its children's."
            )


def _validate_schedule(
    projects: pd.DataFrame,
    wbs: pd.DataFrame,
    activities: pd.DataFrame,
    dependencies: pd.DataFrame,
) -> None:
    """Activities sit on leaf elements inside the baseline; dependencies respect it."""
    leaves = wbs[wbs["is_leaf"].astype(bool)].set_index(["project_id", "wbs_id"]).index
    on = pd.MultiIndex.from_frame(activities[["project_id", "wbs_id"]])
    if not on.isin(leaves).all():
        _fail("Every activity must belong to a leaf WBS element.")

    plan = activities["project_id"].map(
        projects.set_index("project_id")["planned_duration_months"]
    )
    start, finish = (
        activities["planned_start_period"],
        activities["planned_finish_period"],
    )
    if ((start < 1) | (finish < start) | (finish > plan)).any():
        _fail(
            "Activity planned periods must satisfy 1 <= start <= finish <= planned duration."
        )

    if dependencies.empty:
        return
    keyed = activities.set_index(["project_id", "activity_id"])
    pred_key = pd.MultiIndex.from_frame(dependencies[["project_id", "predecessor_id"]])
    succ_key = pd.MultiIndex.from_frame(dependencies[["project_id", "successor_id"]])
    if not (pred_key.isin(keyed.index).all() and succ_key.isin(keyed.index).all()):
        _fail("A dependency names an activity that does not exist.")
    if dependencies.duplicated(["project_id", "predecessor_id", "successor_id"]).any():
        _fail("project_id/predecessor_id/successor_id must be unique in dependencies.")
    lag = pd.to_numeric(dependencies["lag_periods"], errors="coerce")
    if lag.isna().any() or (lag != lag.round()).any():
        _fail("Dependency lag_periods must be whole numbers of periods.")
    if (dependencies["relationship"] != FINISH_TO_START).any() or (lag < 0).any():
        _fail("Dependencies must be finish-to-start with a non-negative lag.")
    pred_finish = keyed.loc[pred_key, "planned_finish_period"].to_numpy()
    succ_start = keyed.loc[succ_key, "planned_start_period"].to_numpy()
    if (pred_finish + lag.to_numpy() >= succ_start).any():
        _fail(
            "A baseline successor starts before its finish-to-start predecessor finishes."
        )
