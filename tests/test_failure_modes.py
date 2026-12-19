"""Failures that must stop a run instead of leaving it looking finished."""

import json
import logging
from unittest.mock import Mock

import pytest
import torch
from stubs import build_stub_trainer

from orbit_kd.config import OrbitConfig
from orbit_kd.models.loading import load_models


def _records(tmp_path):
    lines = (tmp_path / "ckpt" / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_a_failed_final_test_evaluation_fails_the_run(tmp_path):
    """The final record is the run's result; whatever launched the run reads a
    missing one as 'unfinished' only if the process says so."""
    trainer = build_stub_trainer(tmp_path, eval_every=0)
    trainer.train_epoch = Mock(return_value=0.5)
    trainer.evaluator.evaluate = Mock(
        side_effect=FileNotFoundError("data/test_set/sts12_test.csv")
    )

    with pytest.raises(FileNotFoundError):
        trainer.train()

    # No final record: the per-epoch record holds no test result either.
    records = _records(tmp_path)
    assert not any("test" in record and "train" not in record for record in records)
    assert all(record.get("test") is None for record in records)
    # ...but the weights were saved before the evaluation that failed.
    assert (tmp_path / "ckpt" / "checkpoint_epoch_1.pt").is_file()


def test_a_per_epoch_evaluation_failure_is_only_a_warning(tmp_path, caplog):
    trainer = build_stub_trainer(tmp_path, eval_every=1)
    trainer.train_epoch = Mock(return_value=0.5)
    results = {"summary": {"avg_all": 0.5}}
    trainer.evaluator.evaluate = Mock(
        side_effect=[ValueError("malformed split"), results]
    )

    with caplog.at_level(logging.WARNING):
        final = trainer.train()

    assert "evaluation after epoch 1 failed: malformed split" in caplog.text
    # The failed epoch pass is not reused: the final test runs on its own.
    assert final == results
    assert trainer.evaluator.evaluate.call_args_list[-1].kwargs["title"] == "FINAL TEST"
    epoch_record = next(record for record in _records(tmp_path) if "train" in record)
    assert epoch_record["test"] is None


def test_real_encoders_are_never_loaded_onto_the_cpu():
    cpu = torch.device("cpu")

    with pytest.raises(RuntimeError, match="refusing to load"):
        load_models(OrbitConfig(), cpu, cpu)
