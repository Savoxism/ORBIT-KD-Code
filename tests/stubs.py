"""Stub encoders and a stub-built :class:`~orbit_kd.training.trainer.Trainer` for the tests.

``build_trainer`` takes the model loader as an argument, so a test builds a real
run -- teacher cache, target map, data, objective, recorder -- around these stubs
instead of loading a checkpoint. Everything runs on CPU in well under a second.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent


class CharTokenizer:
    """Right-padding character tokenizer that answers the flags the collate sets."""

    def __call__(
        self,
        texts,
        max_length=None,
        truncation=True,
        padding=True,
        return_tensors="pt",
        return_special_tokens_mask=False,
        **_,
    ):
        rows = [[ord(c) % 97 for c in text][:max_length] or [0] for text in texts]
        width = max(len(row) for row in rows)
        input_ids = torch.zeros(len(rows), width, dtype=torch.long)
        attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            attention_mask[index, : len(row)] = 1
        encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
        if return_special_tokens_mask:
            encoded["special_tokens_mask"] = torch.zeros_like(input_ids)
        return encoded


class BatchTokenizer(CharTokenizer):
    """`CharTokenizer`, but returning something with the `.to(device)` that
    ``embed_sentences`` calls on it."""

    def __call__(self, texts, **kwargs):
        from transformers import BatchEncoding

        return BatchEncoding(super().__call__(texts, **kwargs))


class StubTeacher(nn.Module):
    """Stands in for the frozen teacher during the one-off caching pass."""

    def __init__(self, dim: int = 16):
        super().__init__()
        # Spread frequencies, so two different sentences really do land in different
        # places. A constant scale would map every row to a multiple of the all-ones
        # vector, i.e. to one point on the sphere, and no geometry test could say
        # anything about a cloud that has collapsed before the projection sees it.
        self.register_buffer("scale", torch.linspace(0.1, 2.0, dim))
        self.config = SimpleNamespace(hidden_size=dim)

    def forward(self, input_ids, attention_mask=None, return_dict=True, **_):
        # Each position carries a running total of the sentence so far, so the state
        # the pooling reads is a summary of the whole row rather than of its last
        # token -- which is what a real encoder gives, and what stops rows that
        # happen to end on the same character from sharing an embedding.
        mask = (
            attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        )
        running = torch.cumsum(input_ids.float() * mask, dim=1)
        return SimpleNamespace(
            last_hidden_state=torch.sin(running.unsqueeze(-1) * self.scale)
        )


class StubStudent(nn.Module):
    """A student the optimizer can actually step, over a stack of hidden states: an
    embedding, dropout, and one linear layer applied twice."""

    def __init__(self, vocab: int = 128, dim: int = 8, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.config = SimpleNamespace(hidden_size=dim)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        output_hidden_states=False,
        return_dict=True,
        **_,
    ):
        first = self.dropout(self.embedding(input_ids))
        middle = self.linear(first)
        last = self.linear(middle)
        return SimpleNamespace(
            last_hidden_state=last,
            hidden_states=(first, middle, last) if output_hidden_states else None,
        )


def write_corpus(tmp_path: Path, rows: int = 64) -> Path:
    corpus = tmp_path / "train.csv"
    pd.DataFrame(
        {
            # The varying part goes first: max_length truncates, and a corpus whose
            # rows share a long prefix would be `rows` copies of one sentence by the
            # time the teacher sees it.
            "text": [f"row {index} of the training corpus" for index in range(rows)],
        }
    ).to_csv(corpus, index=False)
    return corpus


def stub_models(config, student_device, teacher_device):
    """A ``load`` hook for ``build_trainer``: stub encoders instead of checkpoints."""
    from orbit_kd.models.loading import Models

    student = StubStudent(dim=8).to(student_device)
    teacher = StubTeacher(dim=16).to(teacher_device)
    return Models(student, BatchTokenizer(), teacher, BatchTokenizer())


def stub_config(tmp_path: Path, **overrides):
    """A small CPU run: one epoch of 64 rows in batches of 8."""
    from orbit_kd import OrbitConfig

    settings = dict(
        train_data=str(write_corpus(tmp_path)),
        data_dir=str(REPO_ROOT / "data"),
        cache_dir=str(tmp_path / "cache"),
        save_dir=str(tmp_path / "ckpt"),
        epochs=1,
        batch_size=8,
        max_length=16,
        num_workers=0,
        gauge_align=False,
        use_wandb=False,
    )
    settings.update(overrides)
    return OrbitConfig(**settings)


def build_stub_trainer(tmp_path: Path, *, load=stub_models, **overrides):
    """``build_trainer`` around the stub encoders, with ``overrides`` on the config."""
    from orbit_kd.training.trainer import build_trainer

    return build_trainer(stub_config(tmp_path, **overrides), load=load)
