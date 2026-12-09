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
from synthetic_evm import config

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
