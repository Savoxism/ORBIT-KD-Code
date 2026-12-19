"""The training corpus, its dataset and the collate.

The teacher never runs during training: row ``i`` of the cache is the teacher's
embedding of row ``i`` of the corpus, so the dataset only has to carry the text
and hand the matching cached vector along with it.
"""

from __future__ import annotations

import os

import pandas as pd
import torch
from torch.utils.data import Dataset

from orbit_kd.method.topology import h0_death_times

# The column of the training corpus that holds the sentences.
TEXT_COLUMN = "text"


def read_corpus(path: str | os.PathLike[str]) -> list[str]:
    """The sentences of a training corpus: the ``text`` column of a CSV file.

    Nothing else in the file is read -- no label, pair or source column -- so the
    objective stays unsupervised.
    """
    frame = pd.read_csv(path)
    if TEXT_COLUMN not in frame.columns:
        raise ValueError(
            f"training corpus {path} needs a {TEXT_COLUMN!r} column; "
            f"got {list(frame.columns)}"
        )
    return frame[TEXT_COLUMN].astype(str).tolist()


class TextWithTeacher(Dataset):
    """Corpus sentences paired with their cached teacher embeddings.

    ``teacher_topo`` is the same cache in the teacher's *own* dimension, carried
    only when the topological term is switched on; otherwise it is ``None``.
    """

    def __init__(
        self,
        texts: list[str],
        teacher_cls: torch.Tensor,
        teacher_topo: torch.Tensor | None = None,
    ):
        if len(texts) != len(teacher_cls):
            raise ValueError(
                f"{len(texts)} sentences but {len(teacher_cls)} teacher targets"
            )
        self.texts = list(texts)
        self.teacher_cls = teacher_cls  # [N, d_S] projected targets
        self.teacher_topo = teacher_topo  # [N, d_T] unprojected, or None

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if self.teacher_topo is None:
            return text, self.teacher_cls[idx]
        return text, self.teacher_cls[idx], self.teacher_topo[idx]


class StudentCollate:
    """Tokenize for the student only; the teacher side arrives pre-computed.

    ``build_teacher_deaths``
        The teacher's H0 persistence diagram (its sorted death times) is built here
        instead of in the training step. It is a constant -- a frozen cache under
        no_grad -- and the batch's rows are known at collate time, so a DataLoader
        worker can build it in parallel with the previous step rather than the GPU
        building it on the critical path. It also replaces a ``[B, d_T]``
        host-to-device copy per step with a ``[B - 1]`` one.
    ``topo_batch_size``
        The size of the cloud that diagram describes, when it is not the batch: the
        batch is cut into ``B // b`` chunks of ``b`` rows and the H0 side becomes one
        ``[B // b, b - 1]`` tensor instead of a ``[B - 1]`` vector. The training step
        cuts the student's rows by the same rule, so the two sides stay aligned.
    """

    def __init__(
        self,
        tok_student,
        max_len: int,
        *,
        build_teacher_deaths: bool = False,
        topo_batch_size: int = 0,
    ):
        self.ts = tok_student
        self.max_len = max_len
        self.build_teacher_deaths = bool(build_teacher_deaths)
        self.topo_batch_size = int(topo_batch_size or 0)

    def __call__(self, batch):
        columns = list(zip(*batch))
        texts = columns[0]
        out = {"teacher_cls": torch.stack(columns[1], dim=0)}  # [B, d_S]
        # Present only when the dataset also carries the unprojected teacher cache
        # (the topological term).
        if len(columns) > 2:
            topo = torch.stack(columns[2], dim=0)
            # A single-row tail batch has no MST, so there is no diagram to build.
            if not self.build_teacher_deaths or topo.shape[0] < 2:
                out["teacher_topo"] = topo
            else:
                with torch.no_grad():
                    out["teacher_deaths"] = h0_death_times(
                        topo.float(),
                        metric="chord",
                        sort=True,
                        chunk_size=self.topo_batch_size,
                    )

        encoding = self.ts(
            list(texts),
            max_length=self.max_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        out["input_ids"] = encoding["input_ids"]
        out["attention_mask"] = encoding["attention_mask"]
        return out
