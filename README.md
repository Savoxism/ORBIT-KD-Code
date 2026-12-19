# ORBIT-KD

Official implementation of **ORBIT-KD** from *Equivalent Geometry Does Not Imply Equivalent Distillation Targets*.

ORBIT-KD distills a compact sentence-embedding student from a wider teacher without a learned projector. Teacher embeddings are cached once offline and mapped to the student width by a frozen orthogonalized projection `P_T = P_PCA R`, where `P_PCA` preserves maximum teacher variance and `R` is a corpus-level orthogonal Procrustes rotation fitted to the student and refreshed after each epoch. The student is trained directly with `L = L_end + 0.5 * L_H0`, adding zero extra parameters at training or inference.

## Main Results

Nine-benchmark average (x100, mean ± std over seeds 42, 43, 44):

| Corpus | (a) 109M | (b) 66M | (c) 22M |
| --- | --- | --- | --- |
| 15K | 77.67 ± 0.03 | 76.03 ± 0.11 | 74.86 ± 0.06 |
| 100K | 80.02 ± 0.03 | 78.24 ± 0.05 | 77.48 ± 0.04 |

## Models

### Main pairs

| Pair | Teacher (`--teacher_model`) | `--teacher_pooling` | Student (`--student_model`) | `d_T -> d_S` | Params |
| --- | --- | --- | --- | --- | --- |
| (a) | `Qwen/Qwen3-Embedding-4B` | `last_token` | `google-bert/bert-base-uncased` | 2560 -> 768 | 109M |
| (b) | `BAAI/bge-m3` | `cls` | `nreimers/MiniLMv2-L6-H768-distilled-from-BERT-Base` | 1024 -> 768 | 66M |
| (c) | `Qwen/Qwen3-Embedding-0.6B` | `last_token` | `nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base` | 1024 -> 384 | 22M |

### Teachers above 7B (Appendix)

| Teacher (`--teacher_model`) | `--teacher_pooling` | Student (`--student_model`) | `--cache_batch_size` |
| --- | --- | --- | --- |
| `Qwen/Qwen3-Embedding-8B` | `last_token` | `huawei-noah/TinyBERT_General_4L_312D` | 8 |
| `tencent/WeMM-Embedding-9B` | `native` | `huawei-noah/TinyBERT_General_4L_312D` | 4 |
| `nvidia/NV-Embed-v2` | `native` | `huawei-noah/TinyBERT_General_4L_312D` | 8 |

## Installation

Training requires Python 3.13 and a CUDA (or Apple MPS) GPU. Set up the main training environment and the vLLM environment used for teacher caching:

```bash
# Main training & evaluation environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

# vLLM environment for teacher embedding caching (default)
python3 -m venv .venv-vllm
.venv-vllm/bin/pip install -r requirements-vllm.txt
.venv-vllm/bin/pip install -e . --no-deps
```

## Data

All training corpora and evaluation splits used in the paper are included under `data/`:

```text
data/train_set/train_15k.csv               15K training corpus (Emotion, WiC, STS-B texts)
data/train_set/train_100k.csv              100K training corpus (nine benchmark train texts)
data/train_set/wiki_20k.csv                20K Wikipedia corpus (Appendix D.4)
data/{train,val,test}_set/*.csv            nine evaluation benchmarks
```

## Teacher Cache with vLLM (Default)

Build the offline teacher embedding cache once per `(teacher, corpus)` pair using vLLM. All seeds for the same pair and corpus reuse this cache without reloading the teacher:

```bash
.venv-vllm/bin/orbit-kd cache --teacher_backend vllm \
  --teacher_model Qwen/Qwen3-Embedding-4B --teacher_pooling last_token \
  --train_data data/train_set/train_100k.csv --cache_dir runs/teacher_cache
```

For `native`-pooling appendix teachers (`tencent/WeMM-Embedding-9B`, `nvidia/NV-Embed-v2`) or setups without vLLM, use the Transformers backend (`--teacher_backend hf`) inside `.venv` instead.

## Training and Reproducing Main Results

The default hyperparameters match the paper recipe (`5` epochs, batch size `128`, learning rate `7e-5`, `max_length` `256`, `CLS` student pooling, `L_end + 0.5 * L_H0`, epoch-wise Procrustes refit). Run a single setting with:

```bash
orbit-kd train --teacher_backend vllm \
  --teacher_model Qwen/Qwen3-Embedding-4B --teacher_pooling last_token \
  --student_model google-bert/bert-base-uncased \
  --train_data data/train_set/train_100k.csv \
  --cache_dir runs/teacher_cache --save_dir checkpoints/a/train_100k/seed_42 --seed 42
```

To reproduce all 6 main settings across 3 seeds (3 pairs x 2 corpora x 3 seeds):

```bash
declare -A TEACHER=( [a]=Qwen/Qwen3-Embedding-4B [b]=BAAI/bge-m3 [c]=Qwen/Qwen3-Embedding-0.6B )
declare -A STUDENT=( [a]=google-bert/bert-base-uncased
                     [b]=nreimers/MiniLMv2-L6-H768-distilled-from-BERT-Base
                     [c]=nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base )
declare -A POOLING=( [a]=last_token [b]=cls [c]=last_token )

for pair in a b c; do
  for corpus in train_15k train_100k; do
    .venv-vllm/bin/orbit-kd cache --teacher_backend vllm \
      --teacher_model ${TEACHER[$pair]} --teacher_pooling ${POOLING[$pair]} \
      --train_data data/train_set/$corpus.csv --cache_dir runs/teacher_cache
    for seed in 42 43 44; do
      orbit-kd train --teacher_backend vllm \
        --teacher_model ${TEACHER[$pair]} --teacher_pooling ${POOLING[$pair]} \
        --student_model ${STUDENT[$pair]} --train_data data/train_set/$corpus.csv \
        --cache_dir runs/teacher_cache --save_dir checkpoints/$pair/$corpus/seed_$seed \
        --seed $seed --eval_every 0
    done
  done
done
```

## Evaluation

Training automatically evaluates the final student on all nine benchmarks (Banking77, Emotion, Tweet with macro-F1; MRPC, SciTail, WiC with cosine AP; SICK, STS12, STS-B with Spearman correlation) and writes `metrics.jsonl` to `--save_dir`. To score a saved checkpoint standalone:

```bash
orbit-kd evaluate checkpoints/a/train_100k/seed_42/student --output results.json
```

## Citation

```bibtex
@article{nguyen2026orbitkd,
  title   = {Equivalent Geometry Does Not Imply Equivalent Distillation Targets},
  author  = {Dung Nguyen Quang and An Nguyen Phu and Tung Duong Do and Ho Xuan Hung and Luu Manh Ha and Nguyen Manh Toan},
  journal = {Preprint},
  year    = {2026}
}
```
