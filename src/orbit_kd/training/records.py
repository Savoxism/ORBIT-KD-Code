"""What a run writes: its settings, per-epoch and per-step records, checkpoints and
W&B logs.

Every record carries the run's ``run_id``, so repeated runs into one ``save_dir``
stay separable.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import __version__ as transformers_version

from orbit_kd.config import OrbitConfig

try:
    import wandb
except ImportError:  # optional dependency
    wandb = None

log = logging.getLogger(__name__)

METHOD = "orbit"


def flatten_metrics(prefix: str, values: dict[str, Any]) -> dict[str, float]:
    """``{"a": {"b": 1}}`` -> ``{"prefix/a/b": 1.0}``, numbers only."""
    flat = {}
    for key, value in values.items():
        name = f"{prefix}/{key}"
        if isinstance(value, (int, float)):
            flat[name] = float(value)
        elif isinstance(value, dict):
            flat.update(flatten_metrics(name, value))
    return flat


class RunRecorder:
    """Writes one run's outputs under ``config.save_dir`` (nothing when it is empty).

    ``config.json``         the run's full settings, written once at setup
    ``metrics.jsonl``       one record per epoch, plus setup, gauge refits, final test
    ``step_metrics.jsonl``  one record per optimizer step
    ``checkpoint_epoch_<n>.pt``  the student's weights
    """

    def __init__(self, config: OrbitConfig, *, method: str = METHOD):
        self.config = config
        # The method every record is tagged with.
        self.method = method
        self.run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self.save_dir = Path(config.save_dir) if config.save_dir else None
        self.wandb_run = None
        self._saved_epochs: set[int] = set()

    def _path(self, name: str) -> Path | None:
        if self.save_dir is None:
            return None
        self.save_dir.mkdir(parents=True, exist_ok=True)
        return self.save_dir / name

    # ------------------------------------------------------------------ records

    def dump_config(self, **extra: Any) -> None:
        """Write the run's full settings to ``config.json``."""
        path = self._path("config.json")
        if path is None:
            return
        payload = {
            "run_id": self.run_id,
            "method": self.method,
            "seed": self.config.seed,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "torch": torch.__version__,
            "transformers": transformers_version,
            "config": self.config.to_dict(),
            **extra,
        }
        path.write_text(json.dumps(payload, default=str, indent=2, sort_keys=True))
        log.info(f"Run configuration saved: {path} (run_id={self.run_id})")

    def log(self, record: dict[str, Any]) -> None:
        """Append one record to ``metrics.jsonl``."""
        path = self._path("metrics.jsonl")
        if path is None:
            return
        payload = {"run_id": self.run_id, "method": self.method, "seed": self.config.seed}
        payload.update(record)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=float, sort_keys=True) + "\n")

    def log_steps(self, records: list[dict]) -> None:
        """Append one line per training step to ``step_metrics.jsonl``.

        Kept apart from metrics.jsonl, which stays one record per epoch: the two
        have different row counts and different readers.
        """
        path = self._path("step_metrics.jsonl")
        if path is None or not records:
            return
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps(record, default=float, sort_keys=True) + "\n"
                for record in records
            )

    # -------------------------------------------------------------- checkpoints

    def save_checkpoint(self, student: nn.Module, epoch: int) -> Path | None:
        """Write the student's weights after zero-based ``epoch``.

        The checkpoint is what inference needs and nothing else: the student's
        state dict, the model names, its pooling and the run's settings. ORBIT-KD
        has no trainable parameters of its own and a run is never resumed, so no
        optimizer state is kept. Written to a temporary file and renamed, so an
        interrupted save never leaves a truncated checkpoint behind.
        """
        if epoch in self._saved_epochs:
            return None
        path = self._path(f"checkpoint_epoch_{epoch + 1}.pt")
        if path is None:
            return None
        payload = {
            "epoch": epoch + 1,
            "student_model": self.config.student_model,
            "teacher_model": self.config.teacher_model,
            "student_pooling": self.config.student_pooling,
            "model_state_dict": student.state_dict(),
            "config": self.config.to_dict(),
        }
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        self._saved_epochs.add(epoch)
        log.info(f"Checkpoint saved: {path}")
        return path

    # -------------------------------------------------------------------- W&B

    def start_wandb(self) -> None:
        cfg = self.config
        if not cfg.use_wandb:
            return
        if wandb is None:
            log.warning("wandb is not installed; W&B logging is off")
            return
        mode = os.environ.get("WANDB_MODE", cfg.wandb_mode)
        project = os.environ.get("WANDB_PROJECT", cfg.wandb_project)
        name = os.environ.get("WANDB_RUN_NAME", cfg.wandb_run_name)
        self.wandb_run = wandb.init(
            project=project, name=name, mode=mode, config=cfg.to_dict()
        )
        log.info(f"W&B logging enabled: project={project}, run={name}, mode={mode}")

    def wandb_log(self, values: dict[str, float], step: int) -> None:
        if self.wandb_run is not None:
            self.wandb_run.log(values, step=step)

    def close(self) -> None:
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None
