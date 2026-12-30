"""Project-level conditions: standing cost, project-wide slowdowns, cross-element links.

All three are off by default, so the committed sample does not cover them. Each
is checked by hand-worked examples on single work packages, and then by turning
it on alone in a whole portfolio and comparing with the same portfolio without it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthetic_evm import (
    DEFAULT_SETTINGS,
    SCENARIOS,
    generate_portfolio,
    leaf_periods,
    load_settings,
    settings_from_mapping,
)
from synthetic_evm import engine
from tests.helpers import make_wp

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "stalls_and_shared_conditions.toml"
NO_NOISE = replace(DEFAULT_SETTINGS.cost, wp_month_noise_sd=0.0)
QUIET = replace(SCENARIOS["nominal"], rework_prob=0.0, recovery_premium=0.0)
SEED = 11


def _simulate(wp, months=12):
    return engine._simulate_work_package(
        wp, months, QUIET, np.ones(months), np.random.default_rng(0), NO_NOISE
    )


def _pace(*values):
    return np.array(values, dtype=float)


@pytest.fixture(scope="module")
def example_settings():
    return load_settings(EXAMPLE)


@pytest.fixture(scope="module")
def plain(example_settings):
    """The example's plans with none of the three conditions."""
    settings = replace(
        DEFAULT_SETTINGS,
        wbs_windows=example_settings.wbs_windows,
        work_packages=example_settings.work_packages,
    )
    return settings, generate_portfolio(seed=SEED, settings=settings)


# --- standing cost --------------------------------------------------------------------


def test_a_work_package_on_plan_spends_its_budget_whatever_its_standing_share():
    for share in (0.0, 0.3, 1.0):
        wp = make_wp(bac=1200.0, duration=4)
        wp.standing_share = share
        _, _, ac = _simulate(wp)
        assert ac[:4] == pytest.approx([300.0] * 4)
        assert ac.sum() == pytest.approx(1200.0)


def test_a_stalled_month_earns_nothing_and_costs_the_standing_rate():
    # Works month 1, stalls months 2 and 3, then finishes at the planned rate.
    stall = {"stall_start": 0.25, "stall_length": 0.5, "post_rate": 1.0}
    wp = make_wp(bac=1200.0, duration=4, g_kind="stall", g_params=stall)
    wp.standing_share = 0.25
    _, ev, ac = _simulate(wp)
    # Standing: 0.25 x 1200 / 4 = 75 a month for 6 months; the rest: 225 a working month.
    assert ev[:6] == pytest.approx([300, 0, 0, 300, 300, 300])
    assert ac[:6] == pytest.approx([300, 75, 75, 300, 300, 300])
    assert ac[6:].sum() == 0.0


def test_a_late_start_costs_nothing_before_it_starts():
    wp = make_wp(bac=1200.0, duration=4, actual_start=3)
    wp.standing_share = 0.25
    _, _, ac = _simulate(wp)
    assert ac[:3].sum() == 0.0
    assert ac.sum() == pytest.approx(1200.0)


def test_level_of_effort_keeps_no_standing_share():
    plan = engine.WbsPlan(
        bac=2000.0, logic_type="parallel", work_packages=[make_wp(), make_wp(evt="loe")]
    )
    settings = replace(DEFAULT_SETTINGS.cost, standing_share_range=(0.2, 0.4))
    engine.assign_standing_shares([plan], np.random.default_rng(0), settings)
    assert 0.2 <= plan.work_packages[0].standing_share <= 0.4
    assert plan.work_packages[1].standing_share == 0.0


def test_standing_cost_alone_changes_cost_and_nothing_else(plain, example_settings):
    settings, base = plain
    data = generate_portfolio(seed=SEED, settings=replace(settings, cost=example_settings.cost))
    before, after = leaf_periods(base), leaf_periods(data)
    pd.testing.assert_frame_equal(before.drop(columns="AC"), after.drop(columns="AC"))

    # Between a leaf's first and last earned value, some months earn nothing and
    # cost nothing. Standing cost fills those in wherever a WP is still open.
    keys = [before["project_id"], before["wbs_id"]]
    earned = before["EV"].groupby(keys).cumsum()
    total = before["EV"].groupby(keys).transform("sum")
    quiet = (before["EV"] == 0) & (earned > 0) & (earned < total - 0.005)
    free_before, free_after = (t.loc[quiet, "AC"] == 0 for t in (before, after))
    assert free_after.sum() < free_before.sum()
    assert not (free_after & ~free_before).any()


# --- project-wide slowdowns -----------------------------------------------------------


@pytest.mark.parametrize(
    ("pace", "finish"),
    [
        ((1, 1, 1, 1, 1, 1), 4),  # full months: the planned four
        ((1, 0, 0, 1, 1, 1), 6),  # a two-month stop adds two months
        ((1, 0.5, 0.5, 1, 1, 1), 5),  # two half months add one
        ((0.5, 0.5), 5),  # past the drawn pace, months are full again
        ((), 4),
    ],
)
def test_a_slowdown_delays_the_finish_by_the_working_time_it_takes(pace, finish):
    wp = make_wp(duration=4)
    wp.project_pace = _pace(*pace)
    assert engine.work_package_completion_month(wp) == finish
    _, ev, _ = _simulate(wp)
    assert ev.sum() == pytest.approx(wp.bac)
    assert np.flatnonzero(ev)[-1] + 1 == finish


def test_a_slowdown_counts_from_the_actual_start():
    wp = make_wp(planned_start=1, duration=2, actual_start=3)
    wp.project_pace = _pace(0, 0, 0, 1, 0.5, 0.5, 1)
    assert engine.work_package_completion_month(wp) == 6
    _, ev, _ = _simulate(wp)
    assert ev[:7] == pytest.approx([0, 0, 0, 500, 250, 250, 0])


def test_level_of_effort_ignores_a_slowdown():
    wp = make_wp(duration=4, evt="loe")
    wp.project_pace = _pace(0, 0, 0, 0, 0, 0)
    assert engine.work_package_completion_month(wp) == 4


def test_the_drawn_pace_stays_between_a_stop_and_a_full_month():
    settings = settings_from_mapping(
        {"project_pace": {"events_per_year": 2.0, "pace_range": [0.0, 0.7]}}
    ).project_pace
    pace = engine.make_project_pace(60, np.random.default_rng(3), settings)
    assert pace.min() >= 0.0 and pace.max() == 1.0
    assert (pace < 1.0).any()
    assert engine.make_project_pace(60, np.random.default_rng(3)) is None


def test_slowdowns_alone_keep_the_plan_and_push_finishes_later(plain, example_settings):
    settings, base = plain
    data = generate_portfolio(
        seed=SEED, settings=replace(settings, project_pace=example_settings.project_pace)
    )
    pd.testing.assert_frame_equal(base["activities"], data["activities"])
    pd.testing.assert_frame_equal(base["dependencies"], data["dependencies"])

    def finishes(portfolio):
        leaves = leaf_periods(portfolio)
        return leaves[leaves["EV"] > 0].groupby(["project_id", "wbs_id"])["period"].max()

    delay = finishes(data) - finishes(base)
    assert (delay >= 0).all()
    assert (delay > 0).mean() > 0.2


# --- links between WBS elements -------------------------------------------------------


def _two_elements(first, second):
    return [
        engine.WbsPlan(bac=1.0, logic_type="parallel", work_packages=list(wps))
        for wps in (first, second)
    ]


def test_a_late_predecessor_in_another_element_pushes_the_successor():
    late = make_wp(planned_start=0, duration=3, g_kind="slow", g_params={"rate": 0.5})
    waiting = make_wp(planned_start=3, duration=2)
    plans = _two_elements([late], [waiting])
    every = replace(DEFAULT_SETTINGS.logic, cross_wbs_link_probability=1.0)
    engine.link_across_wbs(plans, np.random.default_rng(0), every)
    engine.resolve_project_schedule(plans)
    assert waiting.cross_predecessor == (0, 0)
    assert late.cross_predecessor is None  # nothing is planned to finish before it starts
    assert waiting.actual_start == 6


def test_the_later_of_two_predecessors_sets_the_start():
    own = make_wp(planned_start=0, duration=2, g_kind="slow", g_params={"rate": 0.5})
    waiting = make_wp(planned_start=3, duration=2, predecessor_idx=0)
    other = make_wp(planned_start=0, duration=3, g_kind="slow", g_params={"rate": 0.5})
    waiting.cross_predecessor = (1, 0)
    engine.resolve_project_schedule(_two_elements([own, waiting], [other]))
    assert waiting.actual_start == 6


def test_cross_links_reach_the_dependencies_table_and_leave_the_plan_alone(
    plain, example_settings
):
    settings, base = plain
    data = generate_portfolio(seed=SEED, settings=replace(settings, logic=example_settings.logic))
    pd.testing.assert_frame_equal(base["activities"], data["activities"])

    def crossing(portfolio):
        element = portfolio["activities"].set_index(["project_id", "activity_id"])["wbs_id"]
        links = portfolio["dependencies"]
        ends = [
            element.loc[pd.MultiIndex.from_frame(links[["project_id", column]])].to_numpy()
            for column in ("predecessor_id", "successor_id")
        ]
        return int((ends[0] != ends[1]).sum())

    assert crossing(base) == 0
    assert crossing(data) > 20


# --- several projects per scenario ----------------------------------------------------


def test_more_projects_per_scenario_only_add_projects():
    one = generate_portfolio(seed=5)
    three = generate_portfolio(seed=5, projects_per_scenario=3)
    count = len(one["projects"])
    assert len(three["projects"]) == 3 * count
    assert (three["projects"].groupby("scenario").size() == 3).all()
    for name, table in one.items():
        first = three[name][three[name]["project_id"].isin(one["projects"]["project_id"])]
        pd.testing.assert_frame_equal(table, first.reset_index(drop=True))


def test_projects_of_one_scenario_differ():
    data = generate_portfolio(seed=5, scenarios=["nominal"], projects_per_scenario=5)
    assert data["projects"]["wbs_partition"].nunique() == 4
    costs = leaf_periods(data).groupby("project_id")["AC"].sum()
    assert costs.nunique() == 5


def test_projects_per_scenario_must_be_positive():
    with pytest.raises(ValueError, match="projects_per_scenario"):
        generate_portfolio(projects_per_scenario=0)
