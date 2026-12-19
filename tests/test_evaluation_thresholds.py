"""Where the pair-classification threshold is calibrated.

Only the pair family carries a decision threshold across splits, so this is the one
place a test score can quietly stop being held out.
"""

import logging
from pathlib import Path

import pytest
from torch import nn

from orbit_kd import cli
from orbit_kd.config import OrbitConfig
from orbit_kd.evaluation import Evaluator, summarize
from orbit_kd.evaluation import evaluator as evaluator_module
from orbit_kd.evaluation.benchmarks import CLASSIFICATION, PAIR, STS, Benchmarks

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PAIR_METRICS = {
    "best_threshold": 0.5,
    "accuracy": 0.8,
    "f1": 0.78,
    "precision": 0.79,
    "recall": 0.77,
    "average_precision": 0.85,
}
SELECTED = {name: 0.42 for name in PAIR}


@pytest.fixture
def benchmarks(monkeypatch):
    """Fake benchmark scorers that record what the evaluator hands them."""
    calls = {}

    def fake_classification(model, tasks, tokenizer):
        calls["classification"] = list(tasks)
        return {entry[1]: {"accuracy": 0.7, "f1": 0.68} for entry in tasks}

    def fake_pair(model, tasks, tokenizer, thresholds=None):
        calls["thresholds"] = thresholds
        return (
            {path: dict(PAIR_METRICS) for path in tasks},
            {index: 0.42 for index in range(len(tasks))},
        )

    def fake_sts(model, tasks, tokenizer):
        return dict.fromkeys(tasks, 0.6)

    monkeypatch.setattr(evaluator_module, "eval_classification_task", fake_classification)
    monkeypatch.setattr(evaluator_module, "eval_pair_task", fake_pair)
    monkeypatch.setattr(evaluator_module, "eval_sts_task", fake_sts)
    return calls


def _evaluator(*, heldout=False):
    return Evaluator(DATA_DIR, pooling="cls", heldout=heldout)


def _evaluate(evaluator, split, **kwargs):
    return evaluator.evaluate(nn.Identity(), None, split, **kwargs)


def test_test_split_reuses_validation_thresholds_under_the_held_out_protocol(benchmarks):
    evaluator = _evaluator(heldout=True)

    _evaluate(evaluator, "validation")
    assert benchmarks["thresholds"] is None  # validation sweeps its own
    assert evaluator.pair_thresholds == SELECTED

    results = _evaluate(evaluator, "test")

    assert benchmarks["thresholds"] == {0: 0.42, 1: 0.42, 2: 0.42}
    assert results["pair_threshold_source"] == "validation"


def test_test_split_without_validation_is_refused_when_held_out(benchmarks):
    with pytest.raises(RuntimeError, match="thresholds selected on validation"):
        _evaluate(_evaluator(heldout=True), "test")


def test_calibrating_on_test_sweeps_the_test_split(benchmarks):
    results = _evaluate(_evaluator(), "test")

    # No thresholds passed in means eval_pair_task sweeps on the split it scores.
    assert benchmarks["thresholds"] is None
    assert results["pair_threshold_source"] == "test"


def test_calibrating_on_test_does_not_need_a_validation_pass(benchmarks):
    evaluator = _evaluator()

    assert evaluator.pair_thresholds is None
    assert _evaluate(evaluator, "test")["pair_threshold_source"] == "test"


def test_calibrating_on_test_leaves_validation_untouched(benchmarks):
    evaluator = _evaluator()

    results = _evaluate(evaluator, "validation")

    assert benchmarks["thresholds"] is None
    assert results["pair_threshold_source"] == "test"
    assert evaluator.pair_thresholds == SELECTED


def test_an_unknown_split_is_rejected(benchmarks):
    with pytest.raises(ValueError, match="split must be one of"):
        _evaluate(_evaluator(), "train")


def test_results_are_keyed_by_benchmark_name(benchmarks):
    results = _evaluate(_evaluator(), "test")

    assert list(results["classification"]) == list(CLASSIFICATION)
    assert list(results["pair"]) == list(PAIR)
    assert results["sts"] == {name: {"spearman": 0.6} for name in STS}
    assert results["summary"] == summarize(results)
    # The headline number is the unweighted mean of the nine primary metrics.
    assert results["summary"]["avg_all"] == pytest.approx((3 * 0.68 + 3 * 0.85 + 3 * 0.6) / 9)


def test_only_a_test_split_is_checked_against_its_validation_split(benchmarks):
    """The third path marks the evaluated split as a test split for the leakage
    check; the probe is always fitted on the benchmark's train split."""
    b = Benchmarks(DATA_DIR)
    evaluator = _evaluator()

    _evaluate(evaluator, "validation")
    assert benchmarks["classification"] == [
        (b.split(name, "train"), b.split(name, "validation")) for name in CLASSIFICATION
    ]

    _evaluate(evaluator, "test")
    assert benchmarks["classification"] == [
        (b.split(name, "train"), b.split(name, "test"), b.split(name, "validation"))
        for name in CLASSIFICATION
    ]


def test_cli_selects_the_held_out_protocol():
    config = cli.config_from_args(cli.build_parser().parse_args(["train", "--heldout_eval"]))

    assert config.heldout_eval is True
    # Naming the held-out protocol moves the threshold sweep onto validation.
    assert config.pair_threshold_source == "validation"


def test_default_eval_config_is_test_only():
    """One evaluation pass per epoch, on the test split, with nothing held out."""
    config = OrbitConfig()

    assert config.heldout_eval is False
    assert config.pair_threshold_source == "test"


def test_cli_opt_out_keeps_test_calibration():
    args = cli.build_parser().parse_args(["train", "--no-heldout_eval"])
    config = cli.config_from_args(args)

    assert config.heldout_eval is False
    assert config.pair_threshold_source == "test"


@pytest.mark.parametrize(
    "argv",
    [
        ["--evaluate_test_each_epoch"],
        ["--pair_threshold_source", "validation"],
    ],
)
def test_the_two_old_protocol_flags_are_gone(argv):
    """They could contradict each other; the one flag that replaced them cannot."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["train", *argv])


def test_the_evaluation_is_titled_by_its_caller(benchmarks, caplog):
    evaluator = _evaluator()

    with caplog.at_level(logging.INFO, logger="orbit_kd"):
        _evaluate(evaluator, "test", title="TEST - EPOCH 3")
    assert "TEST - EPOCH 3" in caplog.text
    # A self-calibrated pair score says so in the table it is printed in.
    assert "pair thresholds calibrated on the test split" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="orbit_kd"):
        _evaluate(evaluator, "test", title="FINAL TEST")
    assert "FINAL TEST" in caplog.text


def test_final_test_runs_validation_once_when_no_epoch_eval_happened(benchmarks):
    # eval_every=0 skips every per-epoch validation; the final test still has to
    # calibrate on validation, so the evaluator runs that pass itself.
    evaluator = _evaluator(heldout=True)

    assert evaluator.pair_thresholds is None
    validation = evaluator.ensure_pair_thresholds(nn.Identity(), None)
    assert validation["pair_threshold_source"] == "test"
    assert evaluator.pair_thresholds == SELECTED
    # Once is enough.
    assert evaluator.ensure_pair_thresholds(nn.Identity(), None) is None

    results = _evaluate(evaluator, "test")
    assert benchmarks["thresholds"] == {0: 0.42, 1: 0.42, 2: 0.42}
    assert results["pair_threshold_source"] == "validation"


def test_final_test_skips_the_extra_validation_when_calibrating_on_test(benchmarks):
    evaluator = _evaluator()

    assert evaluator.ensure_pair_thresholds(nn.Identity(), None) is None

    assert "thresholds" not in benchmarks  # no validation pass was run
    assert evaluator.pair_thresholds is None


def test_missing_benchmark_files_are_reported_before_training(tmp_path):
    """Every file the protocol will read is checked up front, the validation split
    only when the held-out protocol reads it."""
    Evaluator(DATA_DIR, pooling="cls", heldout=True).check_data()

    with pytest.raises(FileNotFoundError, match="--data_dir") as error:
        Evaluator(tmp_path, pooling="cls").check_data()
    assert str(Benchmarks(tmp_path).split("sts12", "test")) in str(error.value)
    assert "_validation.csv" not in str(error.value)

    with pytest.raises(FileNotFoundError) as error:
        Evaluator(tmp_path, pooling="cls", heldout=True).check_data()
    assert str(Benchmarks(tmp_path).split("sts12", "validation")) in str(error.value)
