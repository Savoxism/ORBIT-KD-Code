# scripts/

```text
train.sh   `orbit-kd train` with the pair, corpus and cache taken from the environment
```

## train.sh

```bash
bash scripts/train.sh
TRAIN_DATA=data/train_set/train_100k.csv bash scripts/train.sh --seed 43
```

| variable | default | note |
| --- | --- | --- |
| `STUDENT_MODEL` | `nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base` | |
| `TEACHER_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | |
| `TEACHER_POOLING` | `last_token` | `cls` for `BAAI/bge-m3`; `native` for `tencent/WeMM-Embedding-9B`, `nvidia/NV-Embed-v2` |
| `TRAIN_DATA` | `data/train_set/train_15k.csv` | the paper's 15K corpus |
| `CACHE_DIR` | `runs/teacher_cache` | shared teacher-embedding cache |
| `SAVE_DIR` | `checkpoints/orbit` | the run's outputs |
| `PYTHON` | `.venv/bin/python`, else `python3` | |
| `CUDA_VISIBLE_DEVICES` | `0,1` | student on `cuda:0`, teacher on `cuda:1`; one device holds both |

Every argument is forwarded to `orbit-kd train` after the flags the script sets, so it wins on a repeat. The teacher/student pairs of the paper are listed in the README's Models section.
