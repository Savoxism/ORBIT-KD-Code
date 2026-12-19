"""When a run saves the student and when it evaluates, driven through
:meth:`Trainer.train` with the epoch itself and the benchmarks stubbed out."""

import json
from unittest.mock import Mock

import pytest
import torch
from stubs import build_stub_trainer

from orbit_kd import cli

RESULTS = {"summary": {"avg_all": 0.5}}


def _trainer(tmp_path, **overrides):
    trainer = build_stub_trainer(tmp_path, **overrides)
    trainer.train_epoch = Mock(return_value=0.5)
    trainer.evaluator.evaluate = Mock(return_value=dict(RESULTS))
    return trainer


def _records(tmp_path):
    lines = (tmp_path / "ckpt" / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_save_every_cli_overrides_config_default():
    args = cli.build_parser().parse_args(["train", "--save_every", "3"])

    assert cli.config_from_args(args).save_every == 3


@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_save_every_is_rejected(value):
    args = cli.build_parser().parse_args(["train", "--save_every", value])

    with pytest.raises(ValueError, match="save_every must be positive"):
        cli.config_from_args(args)


def test_five_epoch_periodic_save_schedule_only_selects_epoch_three(tmp_path):
    """save_every=3 over five epochs: the periodic save lands on epoch 3 only, and
    the last epoch is always saved on top of it."""
    trainer = _trainer(tmp_path, epochs=5, save_every=3)

    trainer.train()

    saved = sorted(path.name for path in (tmp_path / "ckpt").glob("checkpoint_epoch_*.pt"))
    assert saved == ["checkpoint_epoch_3.pt", "checkpoint_epoch_5.pt"]
    payload = torch.load(tmp_path / "ckpt" / "checkpoint_epoch_3.pt", map_location="cpu")
    assert payload["epoch"] == 3  # 1-based, like the filename
    assert payload["student_pooling"] == trainer.config.student_pooling
    assert payload["config"]["save_every"] == 3
    assert payload["model_state_dict"].keys() == trainer.student.state_dict().keys()


def test_the_last_epoch_is_saved_once_when_the_schedule_already_lands_on_it(tmp_path):
    trainer = _trainer(tmp_path, epochs=2, save_every=1)
    trainer.recorder.save_checkpoint = Mock(wraps=trainer.recorder.save_checkpoint)

    trainer.train()

    saved = sorted(path.name for path in (tmp_path / "ckpt").glob("checkpoint_epoch_*.pt"))
    assert saved == ["checkpoint_epoch_1.pt", "checkpoint_epoch_2.pt"]
    # The final save is asked for again after the loop, and skipped.
    assert [call.args[1] for call in trainer.recorder.save_checkpoint.call_args_list] == [
        0,
        1,
        1,
    ]


@pytest.mark.parametrize(
    "eval_every, per_epoch, final_pass",
    # With the cadence landing on the last epoch, that epoch's test scores *are*
    # the final ones (same weights), so no second pass runs.
    [(0, 0, True), (1, 3, False), (2, 1, True), (3, 1, False)],
)
def test_train_respects_evaluation_cadence_and_always_reports_a_final_test(
    tmp_path, eval_every, per_epoch, final_pass
):
    trainer = _trainer(tmp_path, epochs=3, save_every=5, eval_every=eval_every)

    final = trainer.train()

    assert trainer.train_epoch.call_count == 3
    titles = [call.kwargs["title"] for call in trainer.evaluator.evaluate.call_args_list]
    splits = [call.args[2] for call in trainer.evaluator.evaluate.call_args_list]
    assert sum("EPOCH" in title for title in titles) == per_epoch
    assert ("FINAL TEST" in titles) is final_pass
    assert set(splits) == {"test"}
    assert final == RESULTS
    records = _records(tmp_path)
    assert records[-1]["test"] == RESULTS
    assert sum("train" in record for record in records) == 3
    # The last save is the final one, after the loop.
    assert sorted(p.name for p in (tmp_path / "ckpt").glob("checkpoint_epoch_*.pt")) == [
        "checkpoint_epoch_3.pt"
    ]


@pytest.mark.parametrize(
    "epochs, eval_every, validations",
    # (3, 2): epoch 2 is validated, epoch 3 is not, so its thresholds would come
    # from older weights -- a fresh validation pass selects them on the final ones.
    [(2, 0, 1), (2, 1, 2), (3, 2, 2)],
)
def test_the_held_out_protocol_validates_per_epoch_and_tests_once(
    tmp_path, epochs, eval_every, validations
):
    """Per-epoch passes score validation; test is scored once, after training, with
    thresholds selected on the final weights -- running a validation pass first if
    the cadence did not end on the last epoch."""
    trainer = _trainer(tmp_path, epochs=epochs, eval_every=eval_every, heldout_eval=True)
    evaluator = trainer.evaluator

    def evaluate(model, tokenizer, split, title=None):
        if split == "validation":
            evaluator.pair_thresholds = {"mrpc": 0.5, "scitail": 0.5, "wic": 0.5}
        elif evaluator.pair_thresholds is None:
            raise AssertionError("test scored before any validation pass")
        return dict(RESULTS)

    evaluator.evaluate = Mock(side_effect=evaluate)

    trainer.train()

    splits = [call.args[2] for call in evaluator.evaluate.call_args_list]
    assert splits == ["validation"] * validations + ["test"]
    epoch_records = [record for record in _records(tmp_path) if "train" in record]
    assert all("validation" in record for record in epoch_records)
    assert not any("test" in record for record in epoch_records)
