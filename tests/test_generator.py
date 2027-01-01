"""The public portfolio contract: arguments, schema, determinism, rounding, horizon.

Concepts
--------
Randomness. A scenario draws from its own generator seeded by (master seed,
CRC32 of the scenario name), so other scenarios never influence its draws. Its
*position* in the run does matter: the project id and the BAC-partition style
are both assigned by position (the styles cycle through ``PARTITION_METHODS``).
A scenario therefore reproduces exactly when it keeps its position, whatever
follows or precedes it elsewhere in the list.

Cent reconciliation. Every amount is rounded to cents, and the residual goes on
the last non-zero element, so each total equals its target exactly in integer
cents. A negative residual larger than that element is taken from earlier
non-zero elements instead, a cent at a time, so no amount goes below zero.

Dynamic horizon. A project reports through max(planned duration, period of its
final earned value). That is checkable from the public tables alone: the last
period with EV > 0 gives the final-EV period.

Native format. Only the leaf WBS elements are simulated; every parent's row is
the sum of its children's, and each cumulative value is the running sum of the
current-period values. The tree's shape comes from its own random stream, so
it never moves the simulated amounts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthetic_evm
from synthetic_evm import SCENARIOS, generate_portfolio, leaf_periods
from synthetic_evm import generator
from synthetic_evm.config import (
    DEFAULT_N_WBS,
    DEFAULT_PLAN_MONTHS,
    DEFAULT_START_DATE,
    DEFAULT_TOTAL_BAC,
    PARTITION_METHODS,
)
from synthetic_evm.native import parent_of
from tests.helpers import DEFAULT_SEED


def _cents(series: pd.Series) -> pd.Series:
    return (series * 100).round().astype("int64")


def _scenario_rows(data, scenario: str) -> pd.DataFrame:
    projects = data["projects"]
    project_id = projects.loc[projects["scenario"] == scenario, "project_id"].item()
    leaves = leaf_periods(data)
    rows = leaves[leaves["project_id"] == project_id]
    return rows.drop(columns="project_id").reset_index(drop=True)


def test_public_api_is_importable():
    for name in synthetic_evm.__all__:
        assert hasattr(synthetic_evm, name), name


# --- arguments -----------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"plan_months": 0},
        {"n_wbs": 0},
        {"scenarios": ["no_such_scenario"]},
        {"scenarios": []},
        {"scenarios": ()},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        generate_portfolio(**kwargs)


def test_error_messages_name_the_problem():
    with pytest.raises(ValueError, match="no_such_scenario"):
        generate_portfolio(scenarios=["no_such_scenario"])
    with pytest.raises(ValueError, match="at least one scenario"):
        generate_portfolio(scenarios=[])


def test_scenarios_may_be_any_iterable():
    data = generate_portfolio(seed=1, scenarios=(name for name in ["nominal"]))
    assert list(data["projects"]["scenario"]) == ["nominal"]


# --- schema ----------------------------------------------------------------------


def test_public_tables_have_the_documented_columns(default_portfolio):
    assert list(default_portfolio) == [
        "projects",
        "wbs",
        "reports",
        "activities",
        "dependencies",
    ]
    assert list(default_portfolio["projects"].columns) == [
        "project_id",
        "scenario",
        "seed",
        "wbs_partition",
        "BAC",
        "planned_duration_months",
        "start_date",
        "schema_version",
    ]
    assert list(default_portfolio["wbs"].columns) == [
        "project_id",
        "wbs_id",
        "parent_wbs_id",
        "level",
        "is_leaf",
        "BAC",
    ]
    assert list(default_portfolio["reports"].columns) == [
        "project_id",
        "wbs_id",
        "period",
        "period_end",
        "PV_cur",
        "EV_cur",
        "AC_cur",
        "PV_cum",
        "EV_cum",
        "AC_cum",
    ]
    assert list(default_portfolio["activities"].columns) == [
        "project_id",
        "activity_id",
        "wbs_id",
        "planned_start_period",
        "planned_finish_period",
        "evt",
    ]
    assert list(default_portfolio["dependencies"].columns) == [
        "project_id",
        "predecessor_id",
        "successor_id",
        "relationship",
        "lag_periods",
    ]


AMOUNTS = ("PV_cur", "EV_cur", "AC_cur", "PV_cum", "EV_cum", "AC_cum")


def test_column_types(default_portfolio):
    projects, wbs, reports, activities, dependencies = (
        default_portfolio[n] for n in default_portfolio
    )
    is_int = pd.api.types.is_integer_dtype
    is_float = pd.api.types.is_float_dtype
    is_text = pd.api.types.is_string_dtype
    is_bool = pd.api.types.is_bool_dtype
    assert all(
        is_text(projects[c])
        for c in ("project_id", "scenario", "wbs_partition", "start_date")
    )
    assert is_text(projects["schema_version"])
    assert is_int(projects["seed"]) and is_int(projects["planned_duration_months"])
    assert is_float(projects["BAC"]) and is_float(wbs["BAC"])
    assert is_text(wbs["wbs_id"]) and is_text(wbs["parent_wbs_id"])
    assert is_int(wbs["level"]) and is_bool(wbs["is_leaf"])
    assert is_text(reports["wbs_id"]) and is_text(reports["period_end"])
    assert is_int(reports["period"])
    assert all(is_float(reports[c]) for c in AMOUNTS)
    assert is_int(activities["planned_start_period"]) and is_int(
        activities["planned_finish_period"]
    )
    assert is_int(dependencies["lag_periods"])


def test_identifier_formats_and_period_numbering(default_portfolio):
    projects = default_portfolio["projects"]
    wbs = default_portfolio["wbs"]
    reports = default_portfolio["reports"]
    assert list(projects["project_id"]) == [
        f"P{i:03d}" for i in range(1, len(projects) + 1)
    ]
    assert (projects["schema_version"] == generator.SCHEMA_VERSION).all()
    assert (projects["start_date"] == DEFAULT_START_DATE).all()
    assert wbs["wbs_id"].str.fullmatch(r"1(\.\d+)*").all()
    assert default_portfolio["activities"]["activity_id"].str.fullmatch(r"A\d{4}").all()
    for _, rows in reports.groupby(["project_id", "wbs_id"]):
        assert list(rows["period"]) == list(range(1, len(rows) + 1))
        ends = pd.to_datetime(rows["period_end"])
        assert ends.dt.is_month_end.all()
        assert ends.iloc[0] == pd.Timestamp(DEFAULT_START_DATE) + pd.offsets.MonthEnd(0)


def test_the_tree_is_three_levels_with_the_simulated_elements_as_leaves(
    default_portfolio,
):
    wbs = default_portfolio["wbs"]
    for _, rows in wbs.groupby("project_id"):
        leaves = rows[rows["is_leaf"]]
        assert len(leaves) == DEFAULT_N_WBS
        assert (leaves["level"] == 3).all()
        assert list(rows.loc[rows["level"] == 1, "wbs_id"]) == ["1"]
        assert rows.loc[rows["level"] == 1, "parent_wbs_id"].isna().all()
        assert (
            rows["parent_wbs_id"].dropna() == rows["wbs_id"].map(parent_of).dropna()
        ).all()
        groups = (rows["level"] == 2).sum()
        assert 2 <= groups <= 4


def test_project_rows_describe_the_run(default_portfolio):
    projects = default_portfolio["projects"]
    assert list(projects["scenario"]) == list(SCENARIOS)
    assert (projects["seed"] == DEFAULT_SEED).all()
    assert (projects["BAC"] == DEFAULT_TOTAL_BAC).all()
    assert (projects["planned_duration_months"] == DEFAULT_PLAN_MONTHS).all()
    cycle = [
        PARTITION_METHODS[i % len(PARTITION_METHODS)] for i in range(len(projects))
    ]
    assert list(projects["wbs_partition"]) == cycle


def test_portfolio_parameters_are_respected():
    data = generate_portfolio(
        seed=3,
        scenarios=["nominal", "cost_overrun"],
        total_bac=5e7,
        plan_months=36,
        n_wbs=4,
        start_date="2027-03-15",
    )
    projects, wbs, leaves = data["projects"], data["wbs"], leaf_periods(data)
    assert (projects["BAC"] == 5e7).all()
    assert (projects["planned_duration_months"] == 36).all()
    assert (projects["start_date"] == "2027-03-15").all()
    assert (wbs[wbs["is_leaf"]].groupby("project_id").size() == 4).all()
    assert (leaves.groupby("project_id")["period"].max() >= 36).all()
    assert (
        data["reports"].loc[data["reports"]["period"] == 1, "period_end"]
        == "2027-03-31"
    ).all()
    after_plan = leaves[leaves["period"] > 36]
    assert np.allclose(after_plan["PV"], 0.0, atol=0.001)


def test_a_single_wbs_element_still_makes_a_tree():
    data = generate_portfolio(seed=3, scenarios=["nominal"], n_wbs=1)
    assert list(data["wbs"]["wbs_id"]) == ["1", "1.1", "1.1.1"]


def test_an_unreadable_start_date_is_rejected():
    with pytest.raises(ValueError):
        generate_portfolio(scenarios=["nominal"], start_date="not a date")


# --- money -------------------------------------------------------------------------


def test_amounts_are_whole_cents_and_reconcile_exactly(default_portfolio):
    projects, wbs, reports = (
        default_portfolio[n] for n in ("projects", "wbs", "reports")
    )
    for frame, columns in ((projects, ["BAC"]), (wbs, ["BAC"]), (reports, AMOUNTS)):
        for column in columns:
            cents = frame[column] * 100
            assert np.allclose(cents, np.round(cents), rtol=0, atol=1e-3), column

    leaf_bac = wbs[wbs["is_leaf"]]
    leaf_sum = _cents(leaf_bac["BAC"]).groupby(leaf_bac["project_id"]).sum()
    project_bac = _cents(projects.set_index("project_id")["BAC"])
    pd.testing.assert_series_equal(
        leaf_sum, project_bac.loc[leaf_sum.index], check_names=False
    )

    leaves = leaf_periods(default_portfolio)
    wbs_bac = _cents(leaf_bac.set_index(["project_id", "wbs_id"])["BAC"])
    for column in ("PV", "EV"):
        total = _cents(leaves.groupby(["project_id", "wbs_id"])[column].sum())
        pd.testing.assert_series_equal(
            total, wbs_bac.loc[total.index], check_names=False
        )


def test_parents_are_the_sum_of_their_children_every_period(default_portfolio):
    wbs, reports = default_portfolio["wbs"], default_portfolio["reports"]
    children = reports.assign(parent=reports["wbs_id"].map(parent_of)).dropna(
        subset=["parent"]
    )
    own = reports.set_index(["project_id", "wbs_id", "period"])
    for column in AMOUNTS:
        summed = _cents(
            children.groupby(["project_id", "parent", "period"])[column].sum()
        )
        pd.testing.assert_series_equal(
            summed,
            _cents(own[column]).loc[summed.index],
            check_names=False,
            check_index=False,
        )
    bac = wbs.set_index(["project_id", "wbs_id"])["BAC"]
    child_bac = _cents(
        wbs.groupby(["project_id", wbs["wbs_id"].map(parent_of)])["BAC"].sum()
    )
    pd.testing.assert_series_equal(
        child_bac,
        _cents(bac).loc[child_bac.index],
        check_names=False,
        check_index=False,
    )


def test_cumulative_values_are_running_sums_and_end_at_the_totals(default_portfolio):
    reports = default_portfolio["reports"]
    by_element = reports.groupby(["project_id", "wbs_id"])
    for column in ("PV", "EV", "AC"):
        running = (
            _cents(reports[column + "_cur"])
            .groupby([reports["project_id"], reports["wbs_id"]])
            .cumsum()
        )
        pd.testing.assert_series_equal(
            running, _cents(reports[column + "_cum"]), check_names=False
        )
    final = by_element.last()
    bac = default_portfolio["wbs"].set_index(["project_id", "wbs_id"])["BAC"]
    for column in ("PV_cum", "EV_cum"):
        pd.testing.assert_series_equal(
            _cents(final[column]), _cents(bac).loc[final.index], check_names=False
        )


@pytest.mark.parametrize("seed", [DEFAULT_SEED, 1, 2])
def test_reporting_horizon_is_the_later_of_plan_and_final_earned_value(seed):
    data = generate_portfolio(seed=seed)
    plan = data["projects"].set_index("project_id")["planned_duration_months"]
    delayed = 0
    for project_id, rows in leaf_periods(data).groupby("project_id"):
        horizon = rows["period"].max()
        final_ev_period = rows.loc[rows["EV"] > 0, "period"].max()
        assert horizon == max(plan[project_id], final_ev_period), project_id
        delayed += horizon > plan[project_id]
    assert delayed > 0  # the extended-horizon branch is exercised


# --- baseline schedule ---------------------------------------------------------------


def test_activities_sit_on_leaves_inside_the_baseline(default_portfolio):
    activities = default_portfolio["activities"]
    wbs = default_portfolio["wbs"]
    leaves = set(
        zip(wbs.loc[wbs["is_leaf"], "project_id"], wbs.loc[wbs["is_leaf"], "wbs_id"])
    )
    assert set(zip(activities["project_id"], activities["wbs_id"])) == leaves
    assert (activities["planned_start_period"] >= 1).all()
    assert (
        activities["planned_finish_period"] >= activities["planned_start_period"]
    ).all()
    assert (activities["planned_finish_period"] <= DEFAULT_PLAN_MONTHS).all()


def test_each_leafs_planned_value_falls_within_its_activities(default_portfolio):
    activities = default_portfolio["activities"]
    window = activities.groupby(["project_id", "wbs_id"]).agg(
        first=("planned_start_period", "min"), last=("planned_finish_period", "max")
    )
    leaves = leaf_periods(default_portfolio)
    earning = (
        leaves[leaves["PV"] > 0]
        .groupby(["project_id", "wbs_id"])["period"]
        .agg(["min", "max"])
    )
    assert (earning["min"] >= window.loc[earning.index, "first"]).all()
    assert (earning["max"] <= window.loc[earning.index, "last"]).all()


def test_dependencies_are_finish_to_start_in_the_baseline(default_portfolio):
    activities = default_portfolio["activities"].set_index(
        ["project_id", "activity_id"]
    )
    dependencies = default_portfolio["dependencies"]
    assert len(dependencies) > 0
    assert (dependencies["relationship"] == "FS").all() and (
        dependencies["lag_periods"] == 0
    ).all()
    pred = activities.loc[
        list(zip(dependencies["project_id"], dependencies["predecessor_id"]))
    ]
    succ = activities.loc[
        list(zip(dependencies["project_id"], dependencies["successor_id"]))
    ]
    assert (pred["wbs_id"].to_numpy() == succ["wbs_id"].to_numpy()).all()
    assert (
        pred["planned_finish_period"].to_numpy()
        < succ["planned_start_period"].to_numpy()
    ).all()


# --- determinism -------------------------------------------------------------------


def test_the_same_seed_reproduces_every_number():
    first = generate_portfolio(seed=7)
    second = generate_portfolio(seed=7)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_a_different_seed_changes_the_simulation():
    first = generate_portfolio(seed=7)["reports"]
    second = generate_portfolio(seed=8)["reports"]
    assert not first.equals(second)


def _stream(seed: int, name: str) -> np.ndarray:
    return generator._scenario_rng(seed, name).random(5)


def test_a_scenarios_random_stream_depends_only_on_the_seed_and_its_name():
    np.testing.assert_array_equal(_stream(7, "nominal"), _stream(7, "nominal"))
    assert not np.array_equal(_stream(7, "nominal"), _stream(7, "cost_overrun"))
    assert not np.array_equal(_stream(7, "nominal"), _stream(8, "nominal"))


def test_the_tree_shape_has_its_own_random_stream():
    def tree() -> np.ndarray:
        return generator._scenario_rng(7, "nominal", generator.TREE_STREAM_KEY).random(5)

    np.testing.assert_array_equal(tree(), tree())
    assert not np.array_equal(tree(), _stream(7, "nominal"))


def test_scenarios_that_follow_a_scenario_do_not_influence_it():
    first = generate_portfolio(seed=5, scenarios=["nominal", "cost_overrun"])
    second = generate_portfolio(seed=5, scenarios=["nominal", "volatile_execution", "ahead_of_plan"])
    pd.testing.assert_frame_equal(
        _scenario_rows(first, "nominal"), _scenario_rows(second, "nominal")
    )


def test_a_scenario_reproduces_when_it_keeps_its_position():
    full = generate_portfolio(seed=5)
    shorter = generate_portfolio(
        seed=5, scenarios=["nominal", "cost_overrun", "schedule_slip", "combined_overrun"]
    )
    pd.testing.assert_frame_equal(
        _scenario_rows(full, "combined_overrun"), _scenario_rows(shorter, "combined_overrun")
    )


def test_moving_a_scenario_changes_its_partition_style_and_so_its_numbers():
    full = generate_portfolio(seed=5)
    alone = generate_portfolio(seed=5, scenarios=["combined_overrun"])

    def style(data) -> str:
        projects = data["projects"]
        return projects.loc[projects["scenario"] == "combined_overrun", "wbs_partition"].item()

    assert style(full) != style(alone)
    assert not _scenario_rows(full, "combined_overrun").equals(
        _scenario_rows(alone, "combined_overrun")
    )


# --- rounding helpers --------------------------------------------------------------


def test_partition_rounding_preserves_the_exact_total_in_cents():
    rng = np.random.default_rng(4)
    for _ in range(200):
        total = round(float(rng.uniform(1e6, 2e8)), 2)
        raw = total * rng.dirichlet(np.full(10, 1.5))
        rounded = generator._round_partition_to_cents(raw, total)
        cents = np.round(rounded * 100)
        assert np.allclose(rounded * 100, cents, rtol=0, atol=1e-3)
        assert int(cents.sum()) == round(total * 100)


def test_series_rounding_reconciles_to_the_target_without_leaving_the_allowed_months():
    rng = np.random.default_rng(6)
    for _ in range(200):
        last = int(rng.integers(8, 25))
        values = np.zeros(30)
        values[3 : last + 1] = rng.uniform(0, 5e5, last - 2)
        target = round(float(values.sum()) + float(rng.uniform(-0.05, 0.05)), 2)

        rounded = generator._round_series_to_target(values, target, last_allowed=last)
        assert int(round(rounded.sum() * 100)) == round(target * 100)
        assert np.all(rounded[last + 1 :] == 0)
        assert np.allclose(rounded * 100, np.round(rounded * 100), rtol=0, atol=1e-3)


def test_series_rounding_known_answers():
    values = np.array([1.004, 2.004, 3.004])
    np.testing.assert_allclose(generator._round_series_to_target(values, 6.01), [1.0, 2.0, 3.01])
    np.testing.assert_allclose(
        generator._round_series_to_target(values, 6.01, last_allowed=1), [1.0, 2.01, 3.0]
    )
    # With nothing earned yet, the residual lands on the last allowed month.
    np.testing.assert_allclose(
        generator._round_series_to_target(np.zeros(3), 0.07, last_allowed=1), [0.0, 0.07, 0.0]
    )
    # A residual below half a cent changes nothing.
    np.testing.assert_allclose(generator._round_series_to_target(values, 6.0), [1.0, 2.0, 3.0])


# --- scenario semantics --------------------------------------------------------------


def test_cost_scenarios_move_the_cost_performance_index_as_named(seed_sweep):
    cpi = seed_sweep.groupby("scenario")["cpi"].mean()
    assert cpi["efficient_execution"] > 1.0 > cpi["cost_overrun"]
    assert cpi["efficient_execution"] - cpi["nominal"] > 0.05
    assert cpi["nominal"] - cpi["cost_overrun"] > 0.05
    assert cpi["nominal"] - cpi["combined_overrun"] > 0.05


def test_schedule_scenarios_finish_later_than_the_others(seed_sweep):
    assert (seed_sweep["horizon"] >= DEFAULT_PLAN_MONTHS).all()
    horizon = seed_sweep.groupby("scenario")["horizon"].mean()
    late = horizon[["schedule_slip", "combined_overrun"]].mean()
    on_plan = horizon[["nominal", "ahead_of_plan", "efficient_execution"]].mean()
    assert late - on_plan > 1.5


def test_a_negative_residual_is_spread_so_no_period_goes_below_a_cent():
    # Rounding each month up leaves 0.03 too much; the last month holds only 0.01.
    values = np.array([1.006, 1.006, 1.006, 0.006])
    rounded = generator._round_series_to_target(values, 3.0)
    assert int(round(rounded.sum() * 100)) == 300
    assert np.all(rounded[np.flatnonzero(values)] >= 0.01)


def test_a_residual_too_large_for_a_cent_each_lets_earlier_periods_reach_zero():
    values = np.array([0.006] * 5)
    rounded = generator._round_series_to_target(values, 0.03)
    assert int(round(rounded.sum() * 100)) == 3
    assert np.all(rounded >= 0)
    kept = generator._round_series_to_target(values, 0.03, keep_last=True)
    assert int(round(kept.sum() * 100)) == 3
    assert np.all(kept >= 0) and kept[-1] == 0.01


@pytest.mark.parametrize(
    ("seed", "total_bac", "n_wbs"), [(17, 1e6, 30), (9, 1e5, 30), (3, 1e4, 30)]
)
def test_small_budgets_spread_over_many_elements_still_validate(seed, total_bac, n_wbs):
    data = generate_portfolio(seed=seed, total_bac=total_bac, n_wbs=n_wbs)
    synthetic_evm.validate_portfolio(data)
