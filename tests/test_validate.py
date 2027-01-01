"""validate_portfolio must fail loudly for each way the public contract can break.

A validator that never fails is worthless, so every test corrupts a valid
portfolio in exactly one way and expects the matching complaint. A change to a
leaf element's current-period value also breaks its parents' roll-ups and its
own cumulative values; the leaf rules are checked first, so the complaint
names the leaf rule that broke.
"""

from __future__ import annotations

import pandas as pd
import pytest

from synthetic_evm import generate_portfolio, settings_from_mapping, validate_portfolio
from tests.helpers import DEFAULT_SEED


def delayed_project(portfolio) -> tuple[str, int, int]:
    """(project_id, planned months, reporting periods) of a project that overruns its baseline."""
    plan = portfolio["projects"].set_index("project_id")["planned_duration_months"]
    horizon = portfolio["reports"].groupby("project_id")["period"].max()
    for project_id, periods in horizon.items():
        if periods > plan[project_id]:
            return project_id, int(plan[project_id]), int(periods)
    raise AssertionError(
        "the default portfolio has no project that overruns its baseline"
    )


def first_leaf_row(portfolio) -> int:
    """Index in ``reports`` of the first row that belongs to a leaf element."""
    wbs = portfolio["wbs"]
    leaves = set(wbs.loc[wbs["is_leaf"], "wbs_id"])
    return int(
        portfolio["reports"].index[portfolio["reports"]["wbs_id"].isin(leaves)][0]
    )


def test_a_valid_portfolio_passes(portfolio):
    assert validate_portfolio(portfolio) is None


def test_a_missing_table(portfolio):
    del portfolio["reports"]
    with pytest.raises(AssertionError, match="Missing public tables"):
        validate_portfolio(portfolio)


def test_duplicate_project_ids(portfolio):
    projects = portfolio["projects"]
    portfolio["projects"] = pd.concat([projects, projects.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError, match="project_id must be unique"):
        validate_portfolio(portfolio)


@pytest.mark.parametrize("table", ["wbs", "reports", "activities"])
def test_duplicate_rows(portfolio, table):
    frame = portfolio[table]
    portfolio[table] = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError, match=f"unique in {table}"):
        validate_portfolio(portfolio)


# --- the WBS tree --------------------------------------------------------------------


def test_a_second_root(portfolio):
    wbs = portfolio["wbs"]
    extra = wbs.iloc[[0]].assign(wbs_id="2", BAC=0.0)
    portfolio["wbs"] = pd.concat([wbs, extra], ignore_index=True)
    with pytest.raises(AssertionError, match="exactly one root"):
        validate_portfolio(portfolio)


def test_an_element_whose_parent_is_missing(portfolio):
    wbs = portfolio["wbs"]
    portfolio["wbs"] = wbs.drop(
        wbs.index[(wbs["project_id"] == "P001") & (wbs["wbs_id"] == "1.1")]
    )
    with pytest.raises(AssertionError, match="parent .* is missing"):
        validate_portfolio(portfolio)


def test_a_parent_id_that_disagrees_with_the_dotted_id(portfolio):
    wbs = portfolio["wbs"]
    wbs.loc[
        (wbs["project_id"] == "P001") & (wbs["wbs_id"] == "1.1.1"), "parent_wbs_id"
    ] = "1.2"
    with pytest.raises(AssertionError, match="parent_wbs_id disagrees"):
        validate_portfolio(portfolio)


def test_a_level_that_disagrees_with_the_dotted_id(portfolio):
    portfolio["wbs"].loc[0, "level"] = 2
    with pytest.raises(AssertionError, match="level disagrees"):
        validate_portfolio(portfolio)


def test_a_parent_marked_as_a_leaf(portfolio):
    portfolio["wbs"].loc[0, "is_leaf"] = True
    with pytest.raises(AssertionError, match="is_leaf"):
        validate_portfolio(portfolio)


def test_a_parent_budget_that_is_not_the_sum_of_its_children(portfolio):
    wbs = portfolio["wbs"]
    wbs.loc[(wbs["project_id"] == "P001") & (wbs["wbs_id"] == "1.1"), "BAC"] += 0.01
    with pytest.raises(AssertionError, match="parent's BAC"):
        validate_portfolio(portfolio)


def test_wbs_budgets_that_do_not_sum_to_the_project_budget(portfolio):
    portfolio["projects"].loc[0, "BAC"] += 0.01
    with pytest.raises(
        AssertionError, match="WBS BAC does not reconcile to project BAC"
    ):
        validate_portfolio(portfolio)


# --- the simulated leaf elements -------------------------------------------------------


def test_a_wbs_that_is_missing_a_period(portfolio):
    reports = portfolio["reports"]
    project = reports[reports["project_id"] == "P001"]
    last = project[
        (project["wbs_id"] == "1.1.1") & (project["period"] == project["period"].max())
    ]
    portfolio["reports"] = reports.drop(last.index)
    with pytest.raises(AssertionError, match="not rectangular"):
        validate_portfolio(portfolio)


def test_planned_value_that_does_not_sum_to_the_wbs_budget(portfolio):
    portfolio["reports"].loc[first_leaf_row(portfolio), "PV_cur"] += 1.0
    with pytest.raises(AssertionError, match="Incremental PV does not reconcile"):
        validate_portfolio(portfolio)


def test_planned_value_after_the_planned_finish(portfolio):
    project_id, plan, _ = delayed_project(portfolio)
    wbs = portfolio["wbs"]
    leaves = set(wbs.loc[(wbs["project_id"] == project_id) & wbs["is_leaf"], "wbs_id"])
    reports = portfolio["reports"]
    in_project = (reports["project_id"] == project_id) & reports["wbs_id"].isin(leaves)
    final_planned = reports[in_project & (reports["period"] == plan)]
    source = final_planned["PV_cur"].idxmax()  # a leaf still earning planned value
    wbs_id = reports.loc[source, "wbs_id"]
    target = reports.index[
        in_project & (reports["wbs_id"] == wbs_id) & (reports["period"] == plan + 1)
    ][0]
    moved = reports.loc[source, "PV_cur"]
    assert moved > 0
    # Moving the amount keeps the leaf total intact, so only the timing check can object.
    reports.loc[target, "PV_cur"] += moved
    reports.loc[source, "PV_cur"] -= moved
    with pytest.raises(
        AssertionError, match="PV exists after the planned project duration"
    ):
        validate_portfolio(portfolio)


def test_a_negative_amount(portfolio):
    portfolio["reports"].loc[first_leaf_row(portfolio), "AC_cur"] = -1.0
    with pytest.raises(AssertionError, match="must be non-negative"):
        validate_portfolio(portfolio)


def test_earned_value_that_does_not_sum_to_the_wbs_budget(portfolio):
    portfolio["reports"].loc[first_leaf_row(portfolio), "EV_cur"] += 1.0
    with pytest.raises(AssertionError, match="EV does not reconcile"):
        validate_portfolio(portfolio)


def test_trailing_periods_after_the_final_earned_value(portfolio):
    project_id, _, horizon = delayed_project(portfolio)
    reports = portfolio["reports"]
    extra = reports[
        (reports["project_id"] == project_id) & (reports["period"] == horizon)
    ].copy()
    extra["period"] = horizon + 1
    extra[["PV_cur", "EV_cur", "AC_cur"]] = 0.0
    portfolio["reports"] = pd.concat([reports, extra], ignore_index=True)
    with pytest.raises(AssertionError, match="trailing months"):
        validate_portfolio(portfolio)


def test_a_horizon_shorter_than_the_baseline(portfolio):
    projects = portfolio["projects"]
    projects.loc[projects["project_id"] == "P001", "planned_duration_months"] = 100
    with pytest.raises(AssertionError, match="ends before the planned duration"):
        validate_portfolio(portfolio)


# --- roll-ups and cumulative values ---------------------------------------------------


def test_a_parent_amount_that_is_not_the_sum_of_its_children(portfolio):
    reports = portfolio["reports"]
    root = (reports["project_id"] == "P001") & (reports["wbs_id"] == "1")
    reports.loc[root & (reports["period"] == 1), "AC_cur"] += 0.01
    reports.loc[root, "AC_cum"] += 0.01  # keep the running sum intact
    with pytest.raises(AssertionError, match="parent's AC_cur"):
        validate_portfolio(portfolio)


def test_a_cumulative_value_that_is_not_the_running_sum(portfolio):
    portfolio["reports"].loc[0, "EV_cum"] += 0.01
    with pytest.raises(AssertionError, match="EV_cum is not the running sum"):
        validate_portfolio(portfolio)


def test_an_element_with_no_reports(portfolio):
    reports = portfolio["reports"]
    root_rows = reports.index[
        (reports["project_id"] == "P001") & (reports["wbs_id"] == "1")
    ]
    portfolio["reports"] = reports.drop(root_rows)
    with pytest.raises(AssertionError, match="exactly the elements"):
        validate_portfolio(portfolio)


# --- baseline schedule ----------------------------------------------------------------


def test_an_activity_on_a_parent_element(portfolio):
    portfolio["activities"].loc[0, "wbs_id"] = "1.1"
    with pytest.raises(AssertionError, match="leaf WBS element"):
        validate_portfolio(portfolio)


def test_an_activity_that_finishes_after_the_baseline(portfolio):
    portfolio["activities"].loc[0, "planned_finish_period"] = 999
    with pytest.raises(AssertionError, match="planned periods"):
        validate_portfolio(portfolio)


def test_a_dependency_on_an_unknown_activity(portfolio):
    portfolio["dependencies"].loc[0, "predecessor_id"] = "A9999"
    with pytest.raises(AssertionError, match="does not exist"):
        validate_portfolio(portfolio)


def test_a_successor_that_starts_before_its_predecessor_finishes(portfolio):
    dependencies = portfolio["dependencies"]
    dependencies.loc[0, "lag_periods"] = 100
    with pytest.raises(AssertionError, match="starts before"):
        validate_portfolio(portfolio)


def test_a_broken_link_between_two_leaf_elements():
    settings = settings_from_mapping({"logic": {"cross_wbs_link_probability": 1.0}})
    data = generate_portfolio(seed=DEFAULT_SEED, settings=settings)
    validate_portfolio(data)
    activities = data["activities"].set_index(["project_id", "activity_id"])
    dependencies = data["dependencies"]
    pred_wbs = activities.loc[
        pd.MultiIndex.from_frame(dependencies[["project_id", "predecessor_id"]]), "wbs_id"
    ].to_numpy()
    succ_wbs = activities.loc[
        pd.MultiIndex.from_frame(dependencies[["project_id", "successor_id"]]), "wbs_id"
    ].to_numpy()
    cross = dependencies.index[pred_wbs != succ_wbs]
    assert len(cross), "expected at least one link between different leaf elements"
    dependencies.loc[cross[0], "lag_periods"] = 100
    with pytest.raises(AssertionError, match="starts before"):
        validate_portfolio(data)


def test_a_duplicate_dependency(portfolio):
    dependencies = portfolio["dependencies"]
    portfolio["dependencies"] = pd.concat(
        [dependencies, dependencies.iloc[[0]]], ignore_index=True
    )
    with pytest.raises(AssertionError, match="unique in dependencies"):
        validate_portfolio(portfolio)


@pytest.mark.parametrize("lag", [float("nan"), 0.5])
def test_a_lag_that_is_not_a_whole_number_of_periods(portfolio, lag):
    dependencies = portfolio["dependencies"]
    dependencies["lag_periods"] = dependencies["lag_periods"].astype(float)
    dependencies.loc[0, "lag_periods"] = lag
    with pytest.raises(AssertionError, match="whole numbers"):
        validate_portfolio(portfolio)


# --- reporting calendar ---------------------------------------------------------------


def test_a_period_end_that_disagrees_with_the_start_date(portfolio):
    portfolio["reports"].loc[0, "period_end"] = "1999-12-31"
    with pytest.raises(AssertionError, match="period_end does not match"):
        validate_portfolio(portfolio)


def test_reports_whose_periods_do_not_start_at_one(portfolio):
    reports = portfolio["reports"]
    reports.loc[(reports["project_id"] == "P001") & (reports["period"] == 1), "period"] = 0
    with pytest.raises(AssertionError, match="not rectangular"):
        validate_portfolio(portfolio)


@pytest.mark.parametrize("which", ["second", "final"])
def test_a_fractional_period(portfolio, which):
    project_id, _, horizon = delayed_project(portfolio)
    period = 2 if which == "second" else horizon
    reports = portfolio["reports"]
    reports["period"] = reports["period"].astype(float)
    rows = (reports["project_id"] == project_id) & (reports["period"] == period)
    reports.loc[rows, "period"] = period + 0.5
    with pytest.raises(AssertionError, match="whole numbers"):
        validate_portfolio(portfolio)
