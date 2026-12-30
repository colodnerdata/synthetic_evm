"""Engine settings: defaults, overrides from TOML, validation, and no stray numbers.

``config.GeneratorSettings`` holds every number that shapes a random draw. The
defaults must reproduce the committed sample (``test_sample_output`` checks
that), overrides must be strict about names, and the engine must not grow new
hard-coded draw parameters.
"""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthetic_evm import (
    DEFAULT_SETTINGS,
    GeneratorSettings,
    generate_portfolio,
    leaf_periods,
    load_settings,
    settings_from_mapping,
    settings_to_dict,
    validate_portfolio,
)
from synthetic_evm import config, engine
from synthetic_evm.config import LogicSettings
from tests.helpers import make_wp

DRAWING_MODULES = [
    Path(config.__file__).with_name(name) for name in ("engine.py", "native.py")
]
DRAW_METHODS = {"uniform", "integers", "normal", "beta", "dirichlet", "poisson", "choice", "random"}


def test_the_default_settings_are_the_dataclass_defaults():
    assert GeneratorSettings() == DEFAULT_SETTINGS
    assert settings_from_mapping({}) == DEFAULT_SETTINGS


def test_the_time_warp_and_logic_defaults_mirror_the_module_tables():
    assert DEFAULT_SETTINGS.time_warp.right_tail == config.G_RIGHT_TAIL
    assert DEFAULT_SETTINGS.logic.profiles == config.WBS_LOGIC_PROFILES
    assert DEFAULT_SETTINGS.work_packages.duration_months == config.WP_DURATION_MONTHS
    assert DEFAULT_SETTINGS.work_packages.duration_probs == config.WP_DURATION_PROBS


def test_settings_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_SETTINGS.cost.period_noise_sd = 0.5


def test_mapping_settings_cannot_be_changed_in_place():
    with pytest.raises(TypeError):
        DEFAULT_SETTINGS.partition.concentration["balanced"] = 1.0
    with pytest.raises(TypeError):
        settings_from_mapping({}).time_warp.right_tail["minor_delay"]["low"] = 0.0
    supplied = {"balanced": 10.0, "moderate": 2.5, "concentrated": 0.7}
    settings = settings_from_mapping({"partition": {"concentration": supplied}})
    supplied["balanced"] = 99.0  # the caller's dict is copied, not kept
    assert settings.partition.concentration["balanced"] == 10.0


def test_toml_rejects_nan_noise(tmp_path):
    path = tmp_path / "experiment.toml"
    path.write_text("[cost]\nperiod_noise_sd = nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be finite"):
        load_settings(path)


def test_toml_overrides_replace_only_the_named_fields(tmp_path):
    path = tmp_path / "experiment.toml"
    path.write_text(
        "[cost]\n"
        "period_noise_sd = 0.02\n"
        "shock_length_range = [1, 4]\n"
        "\n"
        "[wbs_windows]\n"
        "start_spread_fraction = 1\n",
        encoding="utf-8",
    )
    settings = load_settings(path)

    assert settings.cost.period_noise_sd == 0.02
    assert settings.cost.shock_length_range == (1, 4)
    assert settings.wbs_windows.start_spread_fraction == 1.0
    assert isinstance(settings.wbs_windows.start_spread_fraction, float)
    assert settings.cost.wp_month_noise_sd == DEFAULT_SETTINGS.cost.wp_month_noise_sd
    assert settings.evt == DEFAULT_SETTINGS.evt


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"costs": {}}, "Unknown settings groups"),
        ({"cost": {"noise": 0.1}}, "Unknown settings in \\[cost\\]"),
        ({"cost": {"shock_length_range": [3, 1]}}, "low <= high"),
        ({"cost": {"period_noise_sd": -0.1}}, "non-negative"),
        ({"evt": {"longer_probs": {"0_100": 1.0}}}, "may only name"),
        ({"work_packages": {"duration_probs": [0.5, 0.5]}}, "same length"),
        ({"partition": {"dominant_share_range": [0.4, 1.2]}}, "below 1"),
        ({"time_warp": {"tail_caps": {"minor_delay": 0.5}}}, "must name exactly"),
        ({"logic": {"predecessor_gap_scale_months": 0}}, "positive"),
        ({"wbs_tree": {"group_count_range": [0, 3]}}, "group_count_range"),
        ({"cost": {"period_noise_sd": float("nan")}}, "must be finite"),
        ({"spread": {"tail_floor_share": float("inf")}}, "must be finite"),
        ({"partition": {"concentration": {"balanced": 10.0}}}, "must name exactly"),
        ({"partition": {"concentration": {"balanced": 1, "moderat": 1, "concentrated": 1}}}, "must name exactly"),
        ({"work_packages": {"duration_months": [1.9], "duration_probs": [1.0]}}, "whole months"),
        ({"cost": {"standing_share_range": [0.1, 1.2]}}, "standing_share_range"),
        ({"project_pace": {"events_per_year": -1}}, "events_per_year"),
        ({"project_pace": {"pace_range": [0.5, 1.5]}}, "pace_range"),
        ({"logic": {"cross_wbs_link_probability": 1.5}}, "cross_wbs_link_probability"),
        ({"work_packages": {"duration_months": [3, 6], "duration_probs": [1, 1]}}, "sum to 1"),
    ],
)
def test_invalid_overrides_are_rejected_with_a_named_reason(overrides, message):
    with pytest.raises(ValueError, match=message):
        settings_from_mapping(overrides)


def test_a_changed_setting_changes_the_data_and_still_validates():
    noisier = settings_from_mapping({"cost": {"period_noise_sd": 0.05}})
    base = generate_portfolio(scenarios=["nominal"])
    changed = generate_portfolio(scenarios=["nominal"], settings=noisier)

    validate_portfolio(changed)
    # PV and EV do not depend on cost noise; AC does.
    assert base["reports"]["PV_cur"].equals(changed["reports"]["PV_cur"])
    assert not base["reports"]["AC_cur"].equals(changed["reports"]["AC_cur"])


def test_the_tree_setting_changes_the_shape_but_not_the_leaf_amounts():
    flat = settings_from_mapping({"wbs_tree": {"group_count_range": [1, 1]}})
    base = generate_portfolio(scenarios=["nominal"])
    changed = generate_portfolio(scenarios=["nominal"], settings=flat)

    assert (changed["wbs"]["level"] == 2).sum() == 1
    assert not base["wbs"]["wbs_id"].equals(changed["wbs"]["wbs_id"])
    columns = ["period", "PV", "EV", "AC"]
    pd.testing.assert_frame_equal(
        leaf_periods(base)[columns], leaf_periods(changed)[columns]
    )


def test_settings_export_as_plain_json():
    exported = settings_to_dict(DEFAULT_SETTINGS)
    assert set(exported) == {f.name for f in dataclasses.fields(GeneratorSettings)}
    assert json.loads(json.dumps(exported)) == exported
    assert settings_from_mapping(exported) == DEFAULT_SETTINGS


@pytest.mark.parametrize("module", DRAWING_MODULES, ids=lambda path: path.name)
def test_draws_take_no_hard_coded_parameters(module):
    """Every argument of a random draw comes from settings or the scenario, not a literal.

    Zero is allowed: it is a structural value (a normal's mean, a zero-based
    index), not a tuning choice.
    """
    tree = ast.parse(module.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "rng"
            and node.func.attr in DRAW_METHODS
        ):
            continue
        for arg in [*node.args, *(kw.value for kw in node.keywords)]:
            for sub in ast.walk(arg):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, (int, float))
                    and not isinstance(sub.value, bool)
                    and sub.value not in (0, 1)
                ):
                    offenders.append(f"line {node.lineno}: rng.{node.func.attr}(... {sub.value} ...)")
    assert offenders == []


# --- settings the engine must honor at their edges ------------------------------------


def test_a_fixed_window_length_is_honored():
    fixed = dataclasses.replace(DEFAULT_SETTINGS.wbs_windows, span_months_range=(10, 10))
    windows = engine.make_wbs_windows(5, 60, np.random.default_rng(0), fixed)
    assert [end - start + 1 for start, end in windows[:-1]] == [10, 10, 10, 10]
    assert windows[-1][1] == 59  # the last window still reaches the baseline finish


def test_a_milestone_minimum_above_a_short_duration_is_capped():
    settings = dataclasses.replace(DEFAULT_SETTINGS.evt, milestone_count_range=(4, 5))
    resource = np.full(3, 1 / 3)
    weights = engine._planned_pv_weights(
        3, "weighted_milestone", resource, np.random.default_rng(0), settings
    )
    assert weights.sum() == pytest.approx(1.0)


def test_a_tiny_gap_scale_still_links_the_closest_predecessor():
    profiles = {"all": {"weight": 1.0, "link_probability": 1.0}}
    settings = LogicSettings(profiles=profiles, predecessor_gap_scale_months=0.001)
    wps = [make_wp(planned_start=0, duration=2), make_wp(planned_start=3, duration=2)]
    engine._assign_fs_relationships(wps, "all", np.random.default_rng(0), settings)
    assert wps[1].predecessor_idx == 0
