"""Seeding, devices, mixed precision, step timing and finiteness checks."""

from __future__ import annotations

import logging
import random
import time
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.amp import autocast

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_devices() -> tuple[torch.device, torch.device]:
    """``(student, teacher)`` devices.

    Two visible GPUs put the student on ``cuda:0`` and the teacher (used once, to
    build the cache) on ``cuda:1``; one GPU, or Apple MPS, holds both. Without an
    accelerator both are the CPU, which only the tests' stub models may use.
    """
    if torch.cuda.device_count() >= 2:
        return torch.device("cuda:0"), torch.device("cuda:1")
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device, device


def mixed_precision():
    """fp16 autocast on CUDA; a no-op context elsewhere."""
    return autocast("cuda", enabled=torch.cuda.is_available())


def nonfinite_details(name: str, tensor: torch.Tensor) -> str:
    if not torch.is_tensor(tensor):
        return f"{name}: expected tensor, got {type(tensor).__name__}"
    if tensor.is_floating_point() or tensor.is_complex():
        nan_count = int(torch.isnan(tensor).sum().item())
        inf_count = int(torch.isinf(tensor).sum().item())
    else:
        nan_count = 0
        inf_count = 0
    return (
        f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
        f"device={tensor.device}, nan_count={nan_count}, inf_count={inf_count}"
    )


def assert_module_parameters_finite(module: nn.Module, module_name: str) -> None:
    finite_status = None
    for parameter in module.parameters():
        current = torch.isfinite(parameter).all()
        finite_status = current if finite_status is None else finite_status & current

    if finite_status is None or bool(finite_status.item()):
        return

    for name, parameter in module.named_parameters():
        if not bool(torch.isfinite(parameter).all().item()):
            raise RuntimeError(
                f"{module_name} parameters became NaN/Inf: "
                f"{nonfinite_details(name, parameter)}"
            )


class StepTimer:
    """Per-step duration measured on the CUDA stream instead of by stalling on it.

    The straightforward way to time a step -- ``synchronize(); t0 = perf_counter();
    step(); synchronize()`` -- measures the right thing and costs the pipeline the
    very overlap it is there to report. Both synchronisations drain the whole queued
    backlog, so while they run the DataLoader cannot prefetch, the next batch cannot
    start its host-to-device copy, and the CPU cannot enqueue anything: on a small
    student the step is a few milliseconds and the stall is a visible fraction of it.

    A pair of CUDA events records the same interval as timestamps *inside* the
    stream, so the gap they measure still includes any time the GPU spent idle
    waiting for the CPU. The reading is simply taken later: each iteration collects
    whichever earlier steps have since completed (``query()`` never blocks), and
    :meth:`finish` drains the rest at the end of the epoch, where one
    synchronisation costs nothing. Durations come back in step order either way.
    """

    def __init__(self) -> None:
        self.cuda = torch.cuda.is_available()
        self._pending: deque = deque()
        self._seconds: list[float] = []
        self._read = 0
        self._start = None

    def start(self) -> None:
        if self.cuda:
            self._start = torch.cuda.Event(enable_timing=True)
            self._start.record()
        else:
            self._start = time.perf_counter()

    def stop(self) -> None:
        if self._start is None:
            raise RuntimeError("StepTimer.stop() without a matching start()")
        if self.cuda:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._pending.append((self._start, end))
            self._collect()
        else:
            self._seconds.append(time.perf_counter() - self._start)
        self._start = None

    def _collect(self, block: bool = False) -> None:
        while self._pending:
            start, end = self._pending[0]
            # query() is a non-blocking "has the GPU reached this marker yet".
            if not block and not end.query():
                break
            end.synchronize()
            self._seconds.append(start.elapsed_time(end) / 1000.0)
            self._pending.popleft()

    def take_new(self) -> list[float]:
        """Durations that have completed since the last call, in step order."""
        fresh = self._seconds[self._read :]
        self._read = len(self._seconds)
        return fresh

    def finish(self) -> list[float]:
        """Every step's duration, waiting for the stragglers. One synchronisation."""
        self._collect(block=True)
        self._read = len(self._seconds)
        return self._seconds
