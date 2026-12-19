from types import SimpleNamespace

import torch

from orbit_kd.models.profiles import PooledEncoder, RolePrefixTokenizer, model_profile
from orbit_kd.data.teacher_cache import cache_teacher_embeddings


class RecordingTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def __init__(self):
        self.seen = []

    def __call__(self, texts, **kwargs):
        self.seen.append((texts, kwargs))
        return {"input_ids": [[1]] for _ in texts}


class HiddenStateModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask, return_dict=True):
        rows, width = input_ids.shape
        hidden = torch.arange(rows * width * 2, dtype=torch.float32).reshape(rows, width, 2)
        return SimpleNamespace(last_hidden_state=hidden)


class NativeNVTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = []

    def encode(self, texts, instruction, max_length):
        self.calls.append((list(texts), instruction, max_length))
        return torch.tensor([[float(len(text)), 1.0] for text in texts])


def test_tinybert_profile_uses_cls_pooling():
    assert model_profile("huawei-noah/TinyBERT_General_4L_312D") == {
        "pooling": "cls"
    }


def test_role_prefix_tokenizer_applies_query_and_document_prefixes():
    raw = RecordingTokenizer()
    tokenizer = RolePrefixTokenizer(raw, "query: ", "passage: ")
    tokenizer(["alpha"])
    tokenizer.encode_for_role(["beta"], "document")
    assert raw.seen[0][0] == ["query: alpha"]
    assert raw.seen[1][0] == ["passage: beta"]


def test_pooled_encoder_applies_masked_mean():
    encoder = PooledEncoder(HiddenStateModel(), "mean")
    result = encoder(
        input_ids=torch.tensor([[1, 2, 0]]),
        attention_mask=torch.tensor([[1, 1, 0]]),
    )
    assert torch.equal(result["pooled"], torch.tensor([[1.0, 2.0]]))


def test_native_teacher_cache_uses_checkpoint_encoder_and_restores_row_order():
    teacher = NativeNVTeacher()
    cached = cache_teacher_embeddings(
        teacher,
        ["long text", "x", "medium"],
        tokenizer=object(),
        device=torch.device("cpu"),
        max_length=17,
        batch_size=2,
        pooling_method="native",
        use_amp=False,
        teacher_model_name="nvidia/NV-Embed-v2",
    )
    assert torch.equal(cached[:, 0], torch.tensor([9.0, 1.0, 6.0]))
    assert all(instruction == "" for _, instruction, _ in teacher.calls)


