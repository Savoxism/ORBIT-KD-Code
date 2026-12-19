"""What the training loop stopped paying per step, and what it still computes.

Every optimisation here is meant to be invisible in the numbers: the step got
cheaper, not different. So each test pins the equivalence rather than the saving --
the batch still carries what the method reads, the metrics still say what they said,
and the teacher diagram built off the critical path is the one the step would have
built.
"""

import time

import pytest
import torch
from stubs import CharTokenizer, StubTeacher, build_stub_trainer

from orbit_kd.data.corpus import StudentCollate, TextWithTeacher
from orbit_kd.utils.metrics import scalar_metrics
from orbit_kd.utils.runtime import StepTimer
from orbit_kd.method.topology import h0_death_times

# --------------------------------------------------------------------------- #
# scalar_metrics: one device read instead of one per number
# --------------------------------------------------------------------------- #


def test_scalar_metrics_is_what_calling_float_on_each_would_have_built():
    values = {
        "loss_total": torch.tensor(1.25),
        "loss_end": torch.tensor(0.5),
        "cos_final": torch.tensor([0.1, 0.3]).mean(),
    }

    assert scalar_metrics(**values) == {
        name: float(tensor) for name, tensor in values.items()
    }


def test_scalar_metrics_keeps_the_order_it_was_given():
    """The order is what the progress bar and the per-step records read back."""
    metrics = scalar_metrics(
        loss_total=torch.tensor(3.0), loss_end=torch.tensor(1.0), loss_topo=torch.tensor(2.0)
    )

    assert list(metrics) == ["loss_total", "loss_end", "loss_topo"]


def test_scalar_metrics_carries_plain_numbers_through():
    """A criterion may report a constant it already knows next to a tensor."""
    metrics = scalar_metrics(loss_total=torch.tensor(2.0), skipped=0, weight=0.5)

    assert metrics == {"loss_total": 2.0, "skipped": 0.0, "weight": 0.5}
    assert all(isinstance(value, float) for value in metrics.values())


def test_scalar_metrics_reads_the_device_once():
    """The point of the helper: N diagnostics cost one synchronisation, not N. On
    CPU there is nothing to synchronise, so the count is pinned on the stack that
    would have been the read."""
    reads = []
    original = torch.Tensor.tolist

    def counting_tolist(self):
        reads.append(tuple(self.shape))
        return original(self)

    torch.Tensor.tolist = counting_tolist
    try:
        scalar_metrics(**{f"m{i}": torch.tensor(float(i)) for i in range(7)})
    finally:
        torch.Tensor.tolist = original

    assert reads == [(7,)]


def test_scalar_metrics_detaches_so_nothing_holds_the_graph():
    tensor = (torch.randn(4, requires_grad=True) ** 2).mean()

    metrics = scalar_metrics(loss=tensor)

    assert isinstance(metrics["loss"], float)


# --------------------------------------------------------------------------- #
# StepTimer: the same interval, read without stalling the queue
# --------------------------------------------------------------------------- #


def test_the_step_timer_returns_one_duration_per_step_in_order():
    timer = StepTimer()
    for _ in range(5):
        timer.start()
        timer.stop()

    durations = timer.finish()

    assert len(durations) == 5
    assert all(seconds >= 0.0 for seconds in durations)


def test_the_step_timer_measures_the_interval_it_wraps():
    timer = StepTimer()
    timer.start()
    time.sleep(0.02)
    timer.stop()

    assert timer.finish()[0] == pytest.approx(0.02, abs=0.02)


def test_take_new_hands_back_each_duration_exactly_once():
    """The epoch loop folds durations into its moving average as they complete, so
    a duration handed out twice would double-count and one never handed out would
    vanish from the average."""
    timer = StepTimer()
    seen = []
    for _ in range(4):
        timer.start()
        timer.stop()
        seen.extend(timer.take_new())
    seen.extend(timer.take_new())

    assert len(seen) == 4
    assert timer.finish() == seen


def test_stopping_without_starting_is_an_error():
    with pytest.raises(RuntimeError, match="without a matching start"):
        StepTimer().stop()


# --------------------------------------------------------------------------- #
# The cached-teacher collate: it builds what the method is going to read
# --------------------------------------------------------------------------- #


def _batch(rows: int = 4, teacher_dim: int = 6, topo_dim: int = 10, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    texts = [f"premise {index}" for index in range(rows)]
    teacher_cls = torch.randn(rows, teacher_dim, generator=generator)
    teacher_topo = torch.randn(rows, topo_dim, generator=generator)
    dataset = TextWithTeacher(texts, teacher_cls, teacher_topo)
    return [dataset[index] for index in range(rows)], teacher_topo


def test_the_collate_tokenizes_the_sentences_as_they_are():
    """The student side of a batch is the corpus sentences, tokenized exactly as
    they would be on their own, next to their cached targets."""
    samples, _ = _batch()

    batch = StudentCollate(CharTokenizer(), 32)(samples)
    reference = CharTokenizer()(
        [f"premise {index}" for index in range(4)], max_length=32
    )

    assert torch.equal(batch["input_ids"], reference["input_ids"])
    assert torch.equal(batch["attention_mask"], reference["attention_mask"])
    assert torch.equal(
        batch["teacher_cls"], torch.stack([sample[1] for sample in samples])
    )


def test_the_collate_builds_the_teacher_diagram_the_step_would_have_built():
    """Moving it here is a scheduling change: the same reduction, in a DataLoader
    worker in parallel with the previous step instead of on the GPU mid-step."""
    samples, teacher_topo = _batch()

    batch = StudentCollate(CharTokenizer(), 32, build_teacher_deaths=True
    )(samples)

    assert "teacher_deaths" in batch
    assert "teacher_topo" not in batch  # a [B-1] copy replaces the [B, d_T] one
    assert torch.allclose(
        batch["teacher_deaths"],
        h0_death_times(teacher_topo.float(), metric="chord", sort=True),
        atol=1e-7,
    )


def test_without_the_diagram_switch_the_collate_ships_the_raw_cache():
    samples, teacher_topo = _batch()

    batch = StudentCollate(CharTokenizer(), 32)(samples)

    assert torch.equal(batch["teacher_topo"], teacher_topo)
    assert "teacher_deaths" not in batch


def test_a_one_row_tail_batch_has_no_diagram_to_build():
    """B - 1 death times of a batch of one is an empty diagram, and the MST of a
    single point does not exist; the criterion drops the term for that batch."""
    samples, teacher_topo = _batch(rows=1)

    batch = StudentCollate(CharTokenizer(), 32, build_teacher_deaths=True
    )(samples)

    assert "teacher_deaths" not in batch
    assert torch.equal(batch["teacher_topo"], teacher_topo)


# --------------------------------------------------------------------------- #
# End to end: the wiring these pieces run through
# --------------------------------------------------------------------------- #


def test_a_orbit_epoch_runs_end_to_end_through_the_new_wiring(tmp_path):
    """Caching, the projection, the trimmed collate and the event timer are
    separately covered above; this is the one test that runs them in the order a
    real run does."""
    trainer = build_stub_trainer(tmp_path)

    before = trainer.student.linear.weight.detach().clone()
    loss = trainer.train_epoch(0)

    assert loss > 0.0 and torch.isfinite(torch.tensor(loss))
    # The student actually moved.
    assert not torch.equal(before, trainer.student.linear.weight.detach())
    # Every step got a duration, and they came from the event timer, not from a
    # placeholder left behind when the record was buffered.
    metrics = trainer.last_epoch_metrics
    assert metrics["mean_step_seconds"] > 0.0
    assert set(metrics) >= {"loss", "loss_end", "loss_topo", "cos_final"}


def test_the_cache_is_written_once_and_reused_by_the_next_run(tmp_path, monkeypatch):
    """Re-encoding the corpus with a 4B-parameter teacher is the most expensive
    thing in the pipeline, so a second run of the same pair must not do it."""
    first = build_stub_trainer(tmp_path)
    caches = list((tmp_path / "cache").glob("*.pt"))
    assert len(caches) == 1

    encoded = []
    original = StubTeacher.forward

    def counting_forward(self, *args, **kwargs):
        encoded.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StubTeacher, "forward", counting_forward)
    second = build_stub_trainer(tmp_path)

    assert encoded == []  # the teacher never ran the second time
    assert torch.equal(first.targets, second.targets)


def test_a_run_never_tokenizes_the_second_sentence(tmp_path):
    """The saving this is here to protect: nothing but the corpus sentence and its
    cached teacher side is part of the objective, so nothing else reaches the GPU."""
    trainer = build_stub_trainer(tmp_path)

    batch = next(iter(trainer.loader))

    assert set(batch) == {"input_ids", "attention_mask", "teacher_cls", "teacher_deaths"}


def test_the_topology_arm_ships_a_diagram_instead_of_the_teacher_cache(tmp_path):
    """With the H0 term on, the batch carries B-1 death times rather than a
    [B, d_T] copy of the teacher cache, and the term is still computed."""
    trainer = build_stub_trainer(tmp_path, lambda_topo=0.5)

    batch = next(iter(trainer.loader))
    assert "teacher_deaths" in batch
    assert "teacher_topo" not in batch
    assert batch["teacher_deaths"].shape == (batch["teacher_cls"].shape[0] - 1,)

    trainer.train_epoch(0)
    assert trainer.last_epoch_metrics["loss_topo"] > 0.0


def test_without_the_topology_arm_the_batch_carries_no_teacher_cache(tmp_path):
    """lambda_topo=0 switches the term off, and with it the [N, d_T] cache copy."""
    trainer = build_stub_trainer(tmp_path, lambda_topo=0.0)

    batch = next(iter(trainer.loader))

    assert set(batch) == {"input_ids", "attention_mask", "teacher_cls"}


def test_the_topology_arm_reads_the_teachers_own_dimension(tmp_path):
    """The teacher's H0 diagram must come from d_T, not the projected d_S targets."""
    trainer = build_stub_trainer(tmp_path, lambda_topo=0.5)
    batch = next(iter(trainer.loader))

    rows = batch["teacher_cls"].shape[0]
    projected = h0_death_times(batch["teacher_cls"].float(), metric="chord", sort=True)

    assert batch["teacher_cls"].shape[1] == 8  # d_S, after P_T
    assert not torch.allclose(batch["teacher_deaths"], projected, atol=1e-5)
    assert batch["teacher_deaths"].shape == (rows - 1,)


def test_the_collate_cuts_the_teacher_diagram_to_the_topological_batch_size():
    """--topo_batch_size decides the cloud, and the collate is where the teacher's
    side of it is built: one diagram per chunk, stacked, instead of one per batch."""
    samples, teacher_topo = _batch(rows=9)

    batch = StudentCollate(CharTokenizer(), 32, build_teacher_deaths=True, topo_batch_size=4
    )(samples)

    assert batch["teacher_deaths"].shape == (2, 3)  # 9 // 4 clouds, the 9th row out
    assert torch.allclose(
        batch["teacher_deaths"],
        h0_death_times(teacher_topo.float(), metric="chord", sort=True, chunk_size=4),
        atol=1e-7,
    )


def test_a_batch_smaller_than_the_topological_batch_size_is_one_diagram():
    samples, teacher_topo = _batch(rows=4)

    batch = StudentCollate(CharTokenizer(), 32, build_teacher_deaths=True, topo_batch_size=8
    )(samples)

    assert batch["teacher_deaths"].shape == (3,)


def test_the_topological_batch_size_reaches_the_collate_and_the_criterion(tmp_path):
    """The knob is read in two places that have to agree: the collate builds the
    teacher's diagrams from the cache, the step builds the student's from the batch.
    A run where only one of them cut the batch would raise on the first step."""
    trainer = build_stub_trainer(tmp_path, lambda_topo=1.0, topo_batch_size=4)

    collate = trainer.loader.collate_fn
    assert collate.topo_batch_size == 4
    assert trainer.criterion.topo_batch_size == 4
    batch = collate([trainer.loader.dataset[index] for index in range(8)])
    assert batch["teacher_deaths"].shape == (2, 3)  # the batch of 8 as two clouds

    loss = trainer.train_epoch(0)
    assert loss > 0.0 and torch.isfinite(torch.tensor(loss))
    assert trainer.last_epoch_metrics["loss_topo"] > 0.0
