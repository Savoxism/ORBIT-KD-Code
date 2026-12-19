"""The benchmarks a student is scored on, and where each split lives.

Every file is resolved under one data directory (``--data_dir``, ``data`` by
default), so nothing depends on where the package is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CLASSIFICATION = ("banking77", "emotion", "tweet")
PAIR = ("mrpc", "scitail", "wic")
STS = ("sick", "sts12", "stsb")

# Primary metric of each family: the number the summary table averages.
PRIMARY_METRIC = {
    "classification": "f1",
    "pair": "average_precision",
    "sts": "spearman",
}

_SPLIT_DIRS = {"train": "train_set", "validation": "val_set", "test": "test_set"}


@dataclass(frozen=True)
class Benchmarks:
    """Paths of every evaluation file under ``data_dir``."""

    data_dir: Path

    def split(self, name: str, split: str) -> Path:
        """``<data_dir>/<split>_set/<name>_<split>.csv``."""
        return self.data_dir / _SPLIT_DIRS[split] / f"{name}_{split}.csv"

    def sentence_files(self, split: str) -> list[Path]:
        """Every file a sentence-level evaluation of ``split`` reads."""
        files = [self.split(name, split) for name in PAIR + STS]
        for name in CLASSIFICATION:
            # The classification probe is fitted on the benchmark's train split.
            files += [self.split(name, "train"), self.split(name, split)]
        return files
