"""Scoring a student on every benchmark, and the summary table.

:class:`Evaluator` is independent of training: it takes an encoder and its
tokenizer, so the same code scores a model mid-run and a saved checkpoint.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from torch import nn

from orbit_kd.models.profiles import PooledEncoder
from orbit_kd.evaluation.benchmarks import (
    CLASSIFICATION,
    PAIR,
    PRIMARY_METRIC,
    STS,
    Benchmarks,
)
from orbit_kd.evaluation.sentence import eval_classification_task, eval_pair_task, eval_sts_task

log = logging.getLogger(__name__)

SPLITS = ("validation", "test")

_DETAIL_LABELS = {
    "accuracy": "Acc",
    "f1": "F1",
    "precision": "P",
    "recall": "R",
    "average_precision": "AP",
    "spearman": "Spearman",
}


class Evaluator:
    """Scores frozen student embeddings on the classification, pair and STS benchmarks.

    Protocols:

    * default (``heldout=False``): the test split is scored directly and the pair
      decision threshold is swept on it. Pair accuracy/F1 are then an upper bound;
      average precision -- the pair metric the summary uses -- is threshold-free.
    * held-out (``heldout=True``): the pair thresholds are selected on validation
      and reused unchanged on test, so no test label is read before scoring.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        pooling: str,
        heldout: bool = False,
    ):
        self.benchmarks = Benchmarks(Path(data_dir))
        self.pooling = pooling
        self.heldout = heldout
        # Pair thresholds selected by the last validation pass (held-out protocol).
        self.pair_thresholds: dict[str, float] | None = None

    @property
    def threshold_source(self) -> str:
        return "validation" if self.heldout else "test"

    def check_data(self) -> None:
        """Raise ``FileNotFoundError`` now, rather than at the end of training, if a
        benchmark file this evaluator will read is missing."""
        splits = SPLITS if self.heldout else ("test",)
        missing = [
            str(path)
            for split in splits
            for path in self.benchmarks.sentence_files(split)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing evaluation files (see --data_dir):\n  " + "\n  ".join(missing)
            )

    # ------------------------------------------------------------------ scoring

    def evaluate(
        self, model: nn.Module, tokenizer, split: str, *, title: str | None = None
    ) -> dict[str, Any]:
        """Score ``model`` (the bare encoder) on ``split`` and print the table.

        Returns ``{"classification": {name: metrics}, "pair": ..., "sts": ...,
        "retrieval": ..., "pair_threshold_source": ..., "summary": {...}}``.
        """
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        thresholds = None
        if split == "test" and self.heldout:
            if self.pair_thresholds is None:
                raise RuntimeError(
                    "The held-out protocol scores test with thresholds selected on "
                    "validation; evaluate the validation split first."
                )
            thresholds = self.pair_thresholds

        # Evaluation reads the same sentence vector training optimised.
        encoder = PooledEncoder(model, self.pooling)
        b = self.benchmarks
        classification_tasks = []
        for name in CLASSIFICATION:
            entry = (b.split(name, "train"), b.split(name, split))
            if split == "test":
                entry += (b.split(name, "validation"),)
            classification_tasks.append(entry)
        pair_paths = [b.split(name, split) for name in PAIR]

        classification = eval_classification_task(
            encoder, classification_tasks, tokenizer
        )
        pair, selected = eval_pair_task(
            encoder,
            pair_paths,
            tokenizer,
            thresholds=(
                None
                if thresholds is None
                else {i: thresholds[name] for i, name in enumerate(PAIR)}
            ),
        )
        sts = eval_sts_task(encoder, [b.split(name, split) for name in STS], tokenizer)
        if split == "validation":
            self.pair_thresholds = {name: selected[i] for i, name in enumerate(PAIR)}

        def by_name(results: dict, names) -> dict:
            return {name: results[path] for name, path in zip(names, results)}

        results: dict[str, Any] = {
            "classification": by_name(classification, CLASSIFICATION),
            "pair": by_name(pair, PAIR),
            "sts": {
                name: {"spearman": float(value)}
                for name, value in by_name(sts, STS).items()
            },
            # Recorded with every evaluation, so a reader of metrics.jsonl can tell
            # a held-out pair score from a self-calibrated one.
            "pair_threshold_source": "test" if thresholds is None else "validation",
        }
        results["summary"] = summarize(results)
        log.info(format_table(results, title or split.upper()))
        return results

    def ensure_pair_thresholds(self, model: nn.Module, tokenizer) -> dict | None:
        """Under the held-out protocol, run the validation pass the final test needs
        if none has run yet (``eval_every=0``). Returns its results, if it ran."""
        if not self.heldout or self.pair_thresholds is not None:
            return None
        log.info(
            "No validation pass has run; running one now to select the pair "
            "thresholds for the final test evaluation"
        )
        return self.evaluate(model, tokenizer, "validation", title="VALIDATION")


def summarize(results: dict[str, Any]) -> dict[str, float]:
    """``avg_all``: the unweighted mean of the nine sentence-level benchmarks'
    primary metrics (the paper's headline number)."""

    scores = {
        name: float(values[PRIMARY_METRIC[family]])
        for family in ("classification", "pair", "sts")
        for name, values in results.get(family, {}).items()
    }
    if not scores:
        return {}
    # Summed in name order, so the float is the same whatever order the
    # benchmarks were scored in.
    return {"avg_all": sum(scores[name] for name in sorted(scores)) / len(scores)}


def format_table(results: dict[str, Any], title: str) -> str:
    """The evaluation as a fixed-width text table."""
    rows = []
    for family in ("classification", "pair", "sts"):
        metric = PRIMARY_METRIC[family]
        for name, values in results.get(family, {}).items():
            details = " ".join(
                f"{label}={100.0 * float(values[key]):.2f}"
                for key, label in _DETAIL_LABELS.items()
                if isinstance(values.get(key), (int, float))
            )
            rows.append(
                (family, name, metric, f"{100.0 * float(values[metric]):.2f}", details)
            )
    divider = len(rows)
    labels = {"avg_all": "AVG (ALL)"}
    for key, score in results.get("summary", {}).items():
        rows.append(("summary", labels.get(key, key), "mean", f"{100.0 * score:.2f}", ""))

    if results.get("pair_threshold_source") == "test" and results.get("pair"):
        title += "  (pair thresholds calibrated on the test split)"
    headers = ("Family", "Benchmark", "Primary metric", "Score", "Details")
    widths = [
        max([len(headers[i]), *(len(row[i]) for row in rows)])
        for i in range(len(headers))
    ]
    separator = "-+-".join("-" * width for width in widths)
    lines = ["", "=" * len(separator), title, "=" * len(separator)]
    lines.append(" | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append(separator)
    for position, row in enumerate(rows):
        if position == divider:
            lines.append(separator)
        lines.append(" | ".join(row[i].ljust(widths[i]) for i in range(len(row))))
    lines.append("=" * len(separator))
    return "\n".join(lines)
