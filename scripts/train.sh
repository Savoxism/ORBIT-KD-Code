#!/usr/bin/env bash
# Train ORBIT-KD with the paper's recipe (src/orbit_kd/config.py).
#
# Runs from any working directory. The pair, the corpus and the teacher cache are
# environment variables; every argument is forwarded to `orbit-kd train` after the
# flags set here, so it wins on a repeat:
#
#     TRAIN_DATA=data/train_set/train_100k.csv bash scripts/train.sh --seed 43
#     TEACHER_MODEL=Qwen/Qwen3-Embedding-4B STUDENT_MODEL=google-bert/bert-base-uncased \
#         bash scripts/train.sh
#
# Every flag defaults to the config's value, so a setting omitted here is the
# recipe's, not a second default that could drift from it.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The interpreter: $PYTHON, else the repo's own .venv, else python3 from PATH.
if [[ -n "${PYTHON:-}" ]]; then
    PY="$PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PY="$REPO_ROOT/.venv/bin/python"
else
    PY="python3"
fi

# Two visible GPUs put the student on cuda:0 and the teacher (used once, to build
# the cache) on cuda:1; one device holds both.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# The paper's pair (c). TEACHER_POOLING follows the teacher family: last_token for
# Qwen3-Embedding, cls for BGE-M3, native for NV-Embed-v2 / WeMM-Embedding-9B. It
# is applied once, at cache time, so a wrong value is baked into the cache.
STUDENT_MODEL="${STUDENT_MODEL:-nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
TEACHER_POOLING="${TEACHER_POOLING:-last_token}"

# The paper's main corpus (15K texts from Emotion, WiC and STS-B); the appendix
# repeats the runs on data/train_set/train_100k.csv.
TRAIN_DATA="${TRAIN_DATA:-data/train_set/train_15k.csv}"

# Encoding the corpus with the teacher is the most expensive step and never changes
# between runs of the same pair, so the cache lives outside the run. The filename
# is derived from the teacher, the pooling and the corpus contents, so one
# directory holds every cache and a run either finds exactly its own or misses.
CACHE_DIR="${CACHE_DIR:-runs/teacher_cache}"
SAVE_DIR="${SAVE_DIR:-checkpoints/orbit}"

echo "ORBIT-KD: ${TEACHER_MODEL} -> ${STUDENT_MODEL} on ${TRAIN_DATA}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m orbit_kd train \
    --teacher_model "$TEACHER_MODEL" \
    --teacher_pooling "$TEACHER_POOLING" \
    --student_model "$STUDENT_MODEL" \
    --train_data "$TRAIN_DATA" \
    --cache_dir "$CACHE_DIR" \
    --save_dir "$SAVE_DIR" \
    "$@"
