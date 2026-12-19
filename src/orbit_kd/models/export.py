"""Loading a trained student, and exporting it for use outside this repository.

A training run writes ``checkpoint_epoch_<n>.pt`` files and, at the end, the final
student as a directory that both ``transformers`` and ``sentence-transformers``
load directly::

    student/
      config.json, model.safetensors, tokenizer files   AutoModel.from_pretrained
      modules.json, 1_Pooling/, 2_Normalize/, ...        SentenceTransformer(...)
      orbit_kd.json                                      provenance of the weights

The student is the plain encoder: ORBIT-KD adds no parameters, so nothing but the
pooling convention has to travel with the weights.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from orbit_kd.models.profiles import tokenizer_for_model

log = logging.getLogger(__name__)

METADATA_FILE = "orbit_kd.json"
# sentence-transformers pooling-mode flags, per student pooling.
_POOLING_MODES = {"cls": "pooling_mode_cls_token", "mean": "pooling_mode_mean_tokens"}


def save_student(
    model: nn.Module,
    tokenizer,
    output_dir: str | Path,
    *,
    pooling: str,
    max_length: int,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write ``model`` and ``tokenizer`` as a transformers / sentence-transformers
    model directory, with the pooling the student was trained and evaluated with.

    The sentence-transformers pipeline ends in a Normalize module: the student was
    trained and scored on the unit sphere, so its embeddings are compared by cosine.
    """
    if pooling not in _POOLING_MODES:
        raise ValueError(
            f"cannot export pooling {pooling!r}; expected one of {tuple(_POOLING_MODES)}"
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)

    hidden = int(model.config.hidden_size)
    pooling_config = {
        "word_embedding_dimension": hidden,
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": False,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
        _POOLING_MODES[pooling]: True,
    }
    (output / "1_Pooling").mkdir(exist_ok=True)
    (output / "1_Pooling" / "config.json").write_text(
        json.dumps(pooling_config, indent=2)
    )
    (output / "2_Normalize").mkdir(exist_ok=True)
    (output / "sentence_bert_config.json").write_text(
        json.dumps(
            {"max_seq_length": int(max_length), "do_lower_case": False}, indent=2
        )
    )
    modules = [
        {
            "idx": 0,
            "name": "0",
            "path": "",
            "type": "sentence_transformers.models.Transformer",
        },
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
        {
            "idx": 2,
            "name": "2",
            "path": "2_Normalize",
            "type": "sentence_transformers.models.Normalize",
        },
    ]
    (output / "modules.json").write_text(json.dumps(modules, indent=2))
    (output / METADATA_FILE).write_text(
        json.dumps(
            {"pooling": pooling, "max_length": int(max_length), **(metadata or {})},
            indent=2,
            default=str,
        )
    )
    log.info(f"Student exported: {output}")
    return output


def load_student(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, Any, str]:
    """``(model, tokenizer, pooling)`` from a training checkpoint (``.pt``) or an
    exported student directory. The model is in eval mode on ``device``."""
    path = Path(path)
    if path.is_dir():
        metadata = (
            json.loads((path / METADATA_FILE).read_text())
            if (path / METADATA_FILE).is_file()
            else {}
        )
        pooling = metadata.get("pooling") or _pooling_from_sentence_transformers(path)
        model = AutoModel.from_pretrained(path, dtype=torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        name = metadata.get("student_model", str(path))
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        name = payload["student_model"]
        pooling = payload["student_pooling"]
        # The architecture comes from the student's config; the weights from the
        # checkpoint, so the pretrained weights are never downloaded.
        model = AutoModel.from_config(AutoConfig.from_pretrained(name))
        model.load_state_dict(payload["model_state_dict"])
        tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    tokenizer = tokenizer_for_model(tokenizer, name)
    model.to(device).eval()
    return model, tokenizer, pooling


def _pooling_from_sentence_transformers(path: Path) -> str:
    config_file = path / "1_Pooling" / "config.json"
    if config_file.is_file():
        config = json.loads(config_file.read_text())
        for pooling, flag in _POOLING_MODES.items():
            if config.get(flag):
                return pooling
    raise ValueError(f"{path} does not say how its sentence vector is pooled")


def export_checkpoint(checkpoint: str | Path, output_dir: str | Path) -> Path:
    """Export a ``checkpoint_epoch_<n>.pt`` as a model directory."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, tokenizer, pooling = load_student(checkpoint)
    config = payload.get("config", {})
    return save_student(
        model,
        tokenizer,
        output_dir,
        pooling=pooling,
        max_length=int(config.get("max_length", 256)),
        metadata={
            "student_model": payload["student_model"],
            "teacher_model": payload.get("teacher_model"),
            "epoch": payload.get("epoch"),
            "checkpoint": str(checkpoint),
        },
    )
