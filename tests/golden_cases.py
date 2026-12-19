"""Golden numerics: the outputs a refactor must leave unchanged.

Every case below builds its inputs from a fixed seed, runs one piece of the
numerical core and returns a flat ``{name: tensor}`` dict. ``record()`` stores
those dicts in ``tests/golden/golden.pt``; ``tests/test_golden.py`` recomputes
them and compares. A change that is *meant* to move a number re-records the file
in the same commit and says why.

Two layers:

* **unit** cases call a loss, a projection or a metric directly on seeded tensors.
  Module parameters are set by *name* (``_init_by_name``), not by the global RNG,
  so a change in how many parameters a module allocates does not move the values
  of the ones it keeps.
* **e2e** cases build a :class:`~orbit_kd.training.trainer.Trainer` around tiny stub encoders --
  an embedding and a linear layer, never a real checkpoint -- and train one or two
  epochs on CPU. They pin the wiring: which tensors reach which loss, the
  optimizer groups, the schedule, the cache and the target map.

A snapshot of the effective config of every method is kept next to the tensors,
as a JSON-able dict.

Run ``python tests/golden_cases.py`` from the repository root to re-record.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GOLDEN_PATH = REPO_ROOT / "tests" / "golden" / "golden.pt"
SNAPSHOT_PATH = REPO_ROOT / "tests" / "golden" / "snapshots.json"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape, seed: int, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(*shape, generator=_gen(seed)) * scale


def _init_by_name(module: nn.Module, scale: float = 0.3) -> nn.Module:
    """Deterministic parameters keyed by their state-dict name."""
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            seed = zlib.crc32(name.encode())
            parameter.copy_(_randn(*parameter.shape, seed=seed, scale=scale))
    return module


def _ragged_mask(rows: int, width: int, seed: int) -> torch.Tensor:
    lengths = torch.randint(1, width + 1, (rows,), generator=_gen(seed))
    lengths[0] = width
    lengths[-1] = 1  # a single real token
    return (torch.arange(width)[None, :] < lengths[:, None]).long()


def _flatten(prefix: str, value, out: dict) -> None:
    if value is None:
        return
    if torch.is_tensor(value):
        out[prefix] = value.detach().cpu().clone()
    elif isinstance(value, (bool, int, float, np.floating, np.integer)):
        out[prefix] = torch.tensor(float(value), dtype=torch.float64)
    elif isinstance(value, np.ndarray):
        out[prefix] = torch.from_numpy(np.asarray(value, dtype=np.float64))
    elif isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}", item, out)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _flatten(f"{prefix}.{index}", item, out)
    # strings and other non-numeric values are not numerics


def _loss_and_grads(loss, metrics, inputs: dict, module: nn.Module | None = None):
    out: dict = {}
    _flatten("loss", loss, out)
    _flatten("metrics", metrics, out)
    loss.backward()
    for name, tensor in inputs.items():
        if tensor.grad is not None:
            out[f"grad.{name}"] = tensor.grad.detach().clone()
    if module is not None:
        for name, parameter in module.named_parameters():
            if parameter.grad is not None:
                out[f"param_grad.{name}"] = parameter.grad.detach().clone()
    return out


# --------------------------------------------------------------------------- #
# unit cases: criterions
# --------------------------------------------------------------------------- #

B, T, D_S, D_T = 8, 5, 6, 10


def _student_stack(seed: int = 0, layers: int = 3, width: int = D_S):
    states = [
        _randn(B, T, width, seed=seed + index).requires_grad_(True)
        for index in range(layers)
    ]
    return states, _ragged_mask(B, T, seed=seed + 100)


def _orbit_case(**kwargs):
    def case():
        from orbit_kd.method.objective import OrbitKD

        criterion = OrbitKD(**kwargs)
        criterion.diagnostics = True
        states, mask = _student_stack(seed=1)
        teacher = torch.nn.functional.normalize(_randn(B, D_S, seed=11), dim=-1)
        topo = _randn(B, D_T, seed=12)
        loss, metrics = criterion(
            hidden_states=states,
            teacher=teacher,
            attention_mask=mask,
            teacher_topo=topo,
        )
        # grad_norms() is a diagnostic read through autograd; recorded as metrics.
        return _loss_and_grads(
            loss, metrics, {f"h{i}": s for i, s in enumerate(states)}, criterion
        )

    return case


def _topology_case():
    from orbit_kd.method.topology import (
        h0_death_times,
        h0_topological_loss,
        pairwise_distance,
    )

    student = _randn(12, D_S, seed=121).requires_grad_(True)
    teacher = _randn(12, D_T, seed=122)
    out = {}
    for metric in ("chord", "angular", "cosine"):
        out[f"dist.{metric}"] = pairwise_distance(student.detach(), metric=metric)
        out[f"deaths.{metric}"] = h0_death_times(teacher, metric=metric, sort=True)
        for chunk in (0, 4, 5):
            loss = h0_topological_loss(
                student, teacher, metric=metric, chunk_size=chunk
            )
            (grad,) = torch.autograd.grad(loss, student)
            out[f"h0.{metric}.{chunk}"] = loss.detach()
            out[f"h0_grad.{metric}.{chunk}"] = grad
    return out


def _pooling_case():
    from orbit_kd.utils.pooling import pool_sentence_embedding

    hidden = _randn(B, T, D_S, seed=141)
    right = _ragged_mask(B, T, seed=142)
    left = right.flip(dims=[1])
    out = {}
    for method in ("cls", "mean", "last_token"):
        out[f"right.{method}"] = pool_sentence_embedding(hidden, right, method)
        out[f"left.{method}"] = pool_sentence_embedding(hidden, left, method)
    return out


def _diagnostics_case():
    from orbit_kd.method import diagnostics

    a = _randn(16, D_S, seed=151)
    b = _randn(16, D_T, seed=152)
    out = {}
    _flatten("spread", diagnostics.batch_spread(a), out)
    _flatten("erank", diagnostics.effective_rank(a), out)
    _flatten("gram", diagnostics.gram_agreement(a, b), out)
    return out


# --------------------------------------------------------------------------- #
# unit cases: teacher projection and gauge
# --------------------------------------------------------------------------- #


def _projection_case():
    from orbit_kd.method.projection import (
        fit_pca_projection,
        project_teacher_embeddings,
        retained_energy,
    )

    teacher = _randn(64, 12, seed=161) + 0.5 * _randn(1, 12, seed=162)
    teacher = teacher * torch.linspace(2.0, 0.2, 12)
    out = {}
    projection, _ = fit_pca_projection(teacher, out_dim=8)
    # Sign-invariant readings: the projected Gram matrix and the energy.
    out["ppt.pca.True"] = projection @ projection.T
    out["energy.pca.True"] = torch.tensor(float(retained_energy(teacher, projection)))
    y = project_teacher_embeddings(teacher, projection)
    out["gram.pca.True.False.True"] = y @ y.T
    return out


def _gauge_case():
    from orbit_kd.method.projection import fit_gauge_alignment

    targets = torch.nn.functional.normalize(_randn(40, 8, seed=171), dim=-1)
    student = torch.nn.functional.normalize(
        targets @ torch.linalg.qr(_randn(8, 8, seed=172))[0]
        + 0.3 * _randn(40, 8, seed=173)
        + 0.8,
        dim=-1,
    )
    out = {}
    rotation, stats = fit_gauge_alignment(targets, student)
    out["alignment.R"] = rotation
    _flatten("alignment.stats", stats, out)
    return out


def _pair_metric_case():
    from orbit_kd.evaluation.sentence import (
        _cosine_similarity,
        get_metric_pair_classification,
    )

    rng = np.random.default_rng(0)
    left = rng.normal(size=(50, 6)).astype(np.float32)
    right = left + rng.normal(scale=0.8, size=(50, 6)).astype(np.float32)
    labels = (rng.random(50) > 0.4).astype(np.float32)
    scores = (_cosine_similarity(left, right) + 1) / 2
    out = {"cosine": torch.from_numpy(scores.astype(np.float64))}
    _flatten("swept", get_metric_pair_classification(scores, labels), out)
    _flatten(
        "fixed", get_metric_pair_classification(scores, labels, threshold=0.6), out
    )
    return out


def _sts_case():
    """eval_sts on a fixed embedding table: the cosine, the rescale, the Spearman."""
    from orbit_kd.evaluation import sentence as ev

    rng = np.random.default_rng(1)
    left = rng.normal(size=(30, 6)).astype(np.float32)
    right = left + rng.normal(scale=1.0, size=(30, 6)).astype(np.float32)
    frame = pd.DataFrame(
        {
            "sentence1": [f"left {i}" for i in range(30)],
            "sentence2": [f"right {i}" for i in range(30)],
            "score": rng.uniform(0, 5, size=30).round(2),
        }
    )
    table = {
        **dict(zip(frame["sentence1"], left)),
        **dict(zip(frame["sentence2"], right)),
    }
    original_embed, original_read = ev._embed_texts, ev._read_eval_csv
    try:
        ev._embed_texts = lambda model, tok, texts, *a, **k: np.stack(
            [table[t] for t in texts]
        )
        ev._read_eval_csv = lambda path: frame
        spearman = ev.eval_sts(None, None, "sts.csv")
    finally:
        ev._embed_texts, ev._read_eval_csv = original_embed, original_read
    return {"spearman": torch.tensor(float(spearman), dtype=torch.float64)}


# --------------------------------------------------------------------------- #
# e2e cases: the Trainer around stub encoders
# --------------------------------------------------------------------------- #


class _CharTokenizer:
    """Right-padding character tokenizer returning a BatchEncoding."""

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
        from transformers import BatchEncoding

        if isinstance(texts, str):
            texts = [texts]
        rows = [[ord(c) % 97 for c in text][:max_length] or [0] for text in texts]
        width = max(len(row) for row in rows)
        input_ids = torch.zeros(len(rows), width, dtype=torch.long)
        attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            attention_mask[index, : len(row)] = 1
        encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
        if return_special_tokens_mask:
            special = torch.zeros_like(input_ids)
            special[:, 0] = 1
            encoded["special_tokens_mask"] = special
        return BatchEncoding(encoded)


class _StubEncoder(nn.Module):
    """Embedding -> dropout -> linear -> linear, reporting a 4-state stack and,
    on request, attention maps. Not a transformer and never a checkpoint."""

    def __init__(self, vocab=256, dim=8, layers=3, heads=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.layers, self.heads = layers, heads
        self.config = SimpleNamespace(hidden_size=dim, num_hidden_layers=layers)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
        **_,
    ):
        first = self.dropout(self.embedding(input_ids % self.embedding.num_embeddings))
        middle = torch.tanh(self.linear(first))
        last = self.out(middle)
        attentions = None
        if output_attentions:
            length = input_ids.shape[1]
            one = torch.softmax(last @ last.transpose(1, 2), dim=-1)
            attentions = tuple(
                one.unsqueeze(1).expand(-1, self.heads, length, length)
                for _ in range(self.layers)
            )
        return SimpleNamespace(
            last_hidden_state=last,
            hidden_states=(first, middle, last) if output_hidden_states else None,
            attentions=attentions,
        )


class _StubTeacher(nn.Module):
    """A frozen, parameter-free teacher for the one-off caching pass."""

    def __init__(self, dim: int = 12):
        super().__init__()
        self.register_buffer("scale", torch.linspace(0.1, 2.0, dim))
        self.config = SimpleNamespace(hidden_size=dim, num_hidden_layers=4)

    def forward(self, input_ids, attention_mask=None, return_dict=True, **_):
        mask = (
            attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        )
        running = torch.cumsum(input_ids.float() * mask, dim=1)
        return SimpleNamespace(
            last_hidden_state=torch.sin(running.unsqueeze(-1) * self.scale)
        )


SENTENCES = [
    ("the cat rested on the mat", "a dog rested nearby"),
    ("distillation transfers geometry", "the student learns the manifold"),
    ("short row", "another short row"),
    ("tokenizers disagree about words", "alignment repairs the disagreement"),
    ("frozen targets on the sphere", "the gauge rotates the frame"),
    ("teachers are large", "students are small"),
    ("persistence reads the tree", "spanning trees merge clusters"),
    ("one more sentence here", "and its partner there"),
]

# Everything a sweep would set explicitly, so a change of config *defaults* shows up
# in the snapshots rather than here.
TRAINING = dict(
    epochs=2,
    batch_size=8,
    learning_rate=1e-3,
    min_lr=1e-4,
    warmup_ratio=0.1,
    max_length=16,
    num_workers=0,
    seed=7,
    use_wandb=False,
    eval_every=0,
    save_every=100,
    diag_every=1,
)


def _write_corpus(tmp: Path, rows: int = 32) -> Path:
    corpus = tmp / "train.csv"
    pairs = [SENTENCES[i % len(SENTENCES)] for i in range(rows)]
    pd.DataFrame(
        {
            "text": [f"{a} {i}" for i, (a, _) in enumerate(pairs)],
        }
    ).to_csv(corpus, index=False)
    return corpus


def _build_trainer(tmp: Path, overrides: dict):
    from orbit_kd import OrbitConfig
    from orbit_kd.models.loading import Models
    from orbit_kd.training.trainer import build_trainer

    config = OrbitConfig(
        **{
            **TRAINING,
            "train_data": str(_write_corpus(tmp)),
            "data_dir": str(REPO_ROOT / "data"),
            "cache_dir": str(tmp / "cache"),
            "save_dir": str(tmp / "ckpt"),
            **overrides,
        }
    )

    def stub_models(config, student_device, teacher_device):
        # Built after the run's seed, exactly where real encoders would be loaded.
        student = _init_by_name(_StubEncoder(dim=8, layers=2)).to(student_device)
        teacher = _StubTeacher(dim=12).to(teacher_device)
        return Models(student, _CharTokenizer(), teacher, _CharTokenizer())

    return build_trainer(config, load=stub_models)


# Timing and memory are measurements, not numerics.
_VOLATILE = ("seconds", "memory", "step_time")


def _e2e_case(refit: bool = False, **overrides):
    def case():
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            trainer = _build_trainer(Path(tmp), overrides)
            out: dict = {}
            epochs = trainer.config.epochs
            for epoch in range(epochs):
                loss = trainer.train_epoch(epoch)
                out[f"epoch{epoch}.loss"] = torch.tensor(
                    float(loss), dtype=torch.float64
                )
                metrics = {
                    key: value
                    for key, value in trainer.last_epoch_metrics.items()
                    if not any(tag in key for tag in _VOLATILE)
                }
                _flatten(f"epoch{epoch}.metrics", metrics, out)
                if refit and epoch + 1 < epochs:
                    trainer.refit_gauge(epoch)
            for name, tensor in trainer.student.state_dict().items():
                out[f"student.{name}"] = tensor.detach().clone()
            for name, tensor in trainer.criterion.state_dict().items():
                out[f"criterion.{name}"] = tensor.detach().clone()
            out["teacher_cls_all"] = trainer.targets.detach().clone()
            if trainer.target_map.rotation is not None:
                out["gauge_rotation"] = trainer.target_map.rotation.detach().clone()
            summary = trainer.target_map.summary(trainer.config.gauge_refit_every)
            _flatten(
                "setup", {k: v for k, v in summary.items() if k != "gauge_stats"}, out
            )
            trainer.close()
            return out

    return case


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #

UNIT_CASES = {
    "orbit.recipe": _orbit_case(lambda_topo=0.5),
    "orbit.mean_pool": _orbit_case(lambda_topo=0.5, pooling="mean"),
    "topology": _topology_case,
    "pooling": _pooling_case,
    "diagnostics": _diagnostics_case,
    "projection": _projection_case,
    "gauge": _gauge_case,
    "eval.pair_metric": _pair_metric_case,
    "eval.sts": _sts_case,
}

E2E_CASES = {
    "e2e.orbit.recipe": _e2e_case(
        refit=True,
        gauge_align=True,
        gauge_refit_every=1,
        lambda_topo=0.5,
    ),
}

CASES = {**UNIT_CASES, **E2E_CASES}


def run_case(name: str) -> dict:
    torch.manual_seed(0)
    return CASES[name]()


# --------------------------------------------------------------------------- #
# snapshots: effective configs and sweep commands
# --------------------------------------------------------------------------- #

def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def snapshots() -> dict:
    """The effective config of a bare ``orbit-kd train``: the paper's recipe."""
    from orbit_kd.cli import build_parser, config_from_args

    config = config_from_args(build_parser().parse_args(["train"]))
    return {"configs": {"orbit": _jsonable(config.to_dict())}}


# --------------------------------------------------------------------------- #
# recording
# --------------------------------------------------------------------------- #


def record(names: list[str] | None = None) -> None:
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = torch.load(GOLDEN_PATH) if GOLDEN_PATH.exists() and names else {}
    for name in names or list(CASES):
        existing[name] = run_case(name)
        print(f"recorded {name}: {len(existing[name])} tensors")
    torch.save(existing, GOLDEN_PATH)
    if not names:
        SNAPSHOT_PATH.write_text(
            json.dumps(snapshots(), indent=1, sort_keys=True) + "\n"
        )
        print(f"wrote {SNAPSHOT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", help="re-record only these cases")
    parser.add_argument(
        "--snapshots-only", action="store_true", help="rewrite snapshots.json only"
    )
    cli = parser.parse_args()
    if cli.snapshots_only:
        SNAPSHOT_PATH.write_text(
            json.dumps(snapshots(), indent=1, sort_keys=True) + "\n"
        )
    else:
        record(cli.cases or None)
