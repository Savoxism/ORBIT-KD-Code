"""CLI and config wiring: one flag per config field, validated before any model loads."""

import argparse
import dataclasses

import pytest

from orbit_kd import cli
from orbit_kd.config import OrbitConfig


def _config(*argv, command="train"):
    return cli.config_from_args(cli.build_parser().parse_args([command, *argv]))


def test_no_flags_is_the_paper_recipe():
    config = _config()

    assert config == OrbitConfig()
    # The objective is L_end + lambda_topo * L_H0: the endpoint term at weight 1
    # plus the H0 shape term at 0.5.
    assert config.lambda_end == 1.0
    assert config.lambda_topo == 0.5


def test_every_config_field_has_a_flag_of_the_same_name():
    commands = next(
        action
        for action in cli.build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    train = commands.choices["train"]
    flags = {option for action in train._actions for option in action.option_strings}

    for field in dataclasses.fields(OrbitConfig):
        assert f"--{field.name}" in flags, field.name


def test_orbit_flags_override_the_config():
    config = _config(
        "--lambda_end",
        "0.7",
        "--lambda_topo",
        "0.05",
        "--student_pooling",
        "mean",
    )

    assert config.lambda_end == 0.7
    assert config.lambda_topo == 0.05
    assert config.student_pooling == "mean"


def test_the_cache_command_takes_the_same_flags():
    config = _config("--cache_dir", "/tmp/caches", "--max_length", "128", command="cache")

    assert config.cache_dir == "/tmp/caches"
    assert config.max_length == 128


def test_gauge_align_flag_is_tri_state():
    assert _config().gauge_align is OrbitConfig().gauge_align
    assert _config("--no-gauge_align").gauge_align is False
    assert _config("--gauge_align").gauge_align is True


def test_gauge_refit_flag_overrides_the_config():
    assert _config().gauge_refit_every == OrbitConfig().gauge_refit_every
    assert OrbitConfig().gauge_refit_every == 1
    assert _config("--gauge_refit_every", "0").gauge_refit_every == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["--method", "talas"],  # the method switch is gone: ORBIT-KD is the only one
        ["--student_pooling", "last_token"],  # outside the field's choices
        [],  # no command
    ],
)
def test_unknown_flags_and_choices_are_rejected(argv):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv if not argv else ["train", *argv])


def test_orbit_config_round_trips_through_to_dict():
    config = _config("--lambda_topo", "0.25")

    values = config.to_dict()

    assert values["lambda_topo"] == 0.25
    assert values["lambda_end"] == 1.0
    assert OrbitConfig(**values) == config


def test_h0_flags_default_to_the_recipe_and_are_forwarded():
    default = _config()
    assert default.lambda_topo == 0.5

    config = _config("--lambda_topo", "0.1")
    assert config.lambda_topo == 0.1


def test_the_topological_batch_size_defaults_to_the_training_batch():
    """0 means "the cloud is the optimizer's batch", i.e. the term as it always was;
    any b >= 2 is the knob that sets the filtration scale independently."""
    default = _config()
    assert default.topo_batch_size == 0

    config = _config("--batch_size", "128", "--topo_batch_size", "32")
    assert config.batch_size == 128
    assert config.topo_batch_size == 32


@pytest.mark.parametrize("value", ["1", "-4"])
def test_a_topological_batch_size_that_is_not_a_cloud_is_refused(value):
    # Caught before the teacher cache is built, which is the expensive part of a run.
    with pytest.raises(ValueError, match="topo_batch_size"):
        _config("--topo_batch_size", value)


def test_an_invalid_setting_exits_with_status_two_before_anything_loads(caplog):
    assert cli.main(["train", "--topo_batch_size", "1"]) == 2
    assert "topo_batch_size" in caplog.text


def test_every_problem_is_reported_at_once():
    with pytest.raises(ValueError) as error:
        OrbitConfig(batch_size=0, epochs=0, warmup_ratio=1.0)

    message = str(error.value)
    for name in ("batch_size", "epochs", "warmup_ratio"):
        assert name in message


def test_gauge_fit_budget_is_forwarded():
    default = _config()
    assert default.gauge_align_samples == OrbitConfig().gauge_align_samples

    config = _config("--gauge_align_samples", "2048")
    assert config.gauge_align_samples == 2048
