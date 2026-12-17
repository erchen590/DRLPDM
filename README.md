# DRLPDM

Code for **A Dual Reinforcement Learning-Based Collaborative Pruning and Distillation Method for Large Model Compression**.

Repository: https://github.com/erchen590/DRLPDM

The method combines a multi-armed bandit (MAB) for coarse pruning-rate search, a double deep Q-network (DDQN) for fine search, and knowledge distillation from the pruned teacher to a fixed student. The same reward signal, based on distilled student accuracy and teacher compression ratio, is shared by both search stages.

## Repository layout

```text
configs/          Configuration and task registry
models/           Structured pruning, distillation, and model loading
rl/               MAB, DDQN, replay buffer, state, and reward
llama_rldpd/      LLaMA-8B / LLaMA-1B experiments
scripts/          Training, search, evaluation, and inference entry points
tools/            Dataset preparation scripts
data/             Dataset loader source (raw/prepared data are not committed)
results/          Small JSON/CSV metrics produced by the experiments
```

## Environment

The project was run with Python 3.13 and PyTorch 2.6. Install the core dependencies:

```bash
pip install -r requirements.txt
```

Optional packages are listed as comments in `requirements.txt`:

- `pyarrow` for reading SST-2 parquet files;
- `nltk` and `bert-score` for optional metric paths;
- `bitsandbytes` and `accelerate` for the quantized LLaMA experiments.

A CUDA GPU is required for the full experiments. The code defaults to `cuda`; CPU inference is possible by passing `--device cpu` to `scripts/run_inference.py`.

## Models

The default configuration uses:

- teacher: `local_models/bart_large_xsum` (BART-large, XSum);
- student: `local_models/bart_base` (BART-base).

The teacher is fine-tuned **once** per task by `scripts/train_teacher.py`, which writes `best_teacher.pt` to the configured output directory. The student is not pre-trained or pre-distilled; each search rollout starts from the base student checkpoint. Run `train_teacher.py` only on a fresh output directory, then keep the resulting checkpoint.

Model weights are not included in this repository. The corresponding public model pages are:

- BART: https://huggingface.co/facebook/bart-large-xsum and https://huggingface.co/facebook/bart-base
- BERT: https://huggingface.co/google-bert/bert-base-uncased and https://huggingface.co/google-bert/bert-large-uncased
- DistilBERT: https://huggingface.co/distilbert/distilbert-base-uncased
- LLaMA 3 8B Instruct: https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct
- LLaMA 3.2 1B Instruct: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct

For the default BART setup, place the downloaded model directories at `local_models/bart_large_xsum` and `local_models/bart_base`. Alternatively, set environment variables to Hugging Face model IDs or local paths:

```bash
export RLDPD_TEACHER_MODEL=/path/to/teacher
export RLDPD_STUDENT_MODEL=/path/to/student
export RLDPD_MODEL_ROOT=/path/to/local_models
export RLDPD_OUTPUT_ROOT=/path/to/outputs
export RLDPD_CACHE_DIR=/path/to/hf_cache
```

## Data preparation

Raw and preprocessed datasets are not redistributed. Download each dataset from its official page and run the corresponding preparation script from the repository root. The prepared CSVs are written to `data_prepared/` and are ignored by Git.

| Task | Public source | Expected raw input | Preparation |
|---|---|---|---|
| SST-2 | https://huggingface.co/datasets/nyu-mll/glue | `data/sst2_local/train-00000-of-00001.parquet`, `validation-00000-of-00001.parquet` | `python tools/prepare_sst2_parquet.py` |
| AG News | https://huggingface.co/datasets/fancyzhx/ag_news | `data/agnews/train.txt`, `data/agnews/test.txt` | `python tools/prepare_agnews_txt.py` |
| IMDb | https://huggingface.co/datasets/stanfordnlp/imdb | extracted `aclImdb` under `data/imdb/` | `python tools/prepare_imdb.py` |
| SQuAD v1.1 | https://huggingface.co/datasets/rajpurkar/squad | `data/squad/train-v1.1.json`, `data/squad/dev-v1.1.json` | `python tools/prepare_squad_v1.py` |
| XSum | https://huggingface.co/datasets/EdinburghNLP/xsum | `data/xsum/xsum_train.csv`, `data/xsum/xsum_validation.csv` | `python tools/prepare_xsum_full.py` |
| CodeXGLUE | https://github.com/microsoft/CodeXGLUE | `data/codexglue/train.txt`, `data/codexglue/valid.txt` (GitHub URL + line range per line) | `python tools/prepare_codexglue.py` |
| WikiText (LLaMA) | https://huggingface.co/datasets/Salesforce/wikitext | plain text at `data/wiki/train.txt` | no conversion script |

The scripts require the column names shown in `configs/task_registry.py`. Use the official dataset version, record its revision or access date, and cite the dataset paper in derivative work.

## Running the default XSum experiment

Run from the repository root:

```bash
# 1. Fine-tune the teacher once and save outputs/RL-baseline05/best_teacher.pt
python scripts/train_teacher.py

# 2. Run MAB, DDQN, final pruning, final distillation, and save the student
python scripts/run_full_rl_dpd.py
```

`run_full_rl_dpd.py` automatically invokes the MAB and DDQN stages when their JSON results are missing. The stages can also be run separately:

```bash
python scripts/run_mab_stage.py
python scripts/run_ddqn_stage.py
python scripts/run_full_rl_dpd.py
```

The default output directory is `outputs/RL-baseline05/`. It contains:

```text
best_teacher.pt
mab_top_rates.json
ddqn_best_rate.json
final_summary.json
final_student_model/
```

Large checkpoints and model directories are ignored by Git.

### Other tasks

Set the task and output directory, provide matching local models, prepare the task data, and run the same sequence:

```bash
export RLDPD_TASK_NAME=sst2
export RLDPD_OUTPUT_DIR=outputs/sst2
export RLDPD_TEACHER_MODEL=/path/to/teacher
export RLDPD_STUDENT_MODEL=/path/to/student

python scripts/train_teacher.py
python scripts/run_full_rl_dpd.py
```

Available task names are defined in `configs/task_registry.py`: `sst2`, `agnews`, `imdb`, `squad`, `xsum`, and `codexglue`.

## Baselines, ablations, and inference

```bash
# Comparison methods at a fixed pruning rate
python scripts/run_baseline.py

# Ablation suite
python scripts/run_ablation_suite.py

# Compare final student and teacher metrics
python scripts/compare_results.py

# Single-query classification inference
python scripts/run_inference.py \
  --model_dir outputs/RL-baseline05/final_student_model \
  --text "this movie is wonderful"
```

## LLaMA extension

Place the LLaMA teacher and student under `local_models/llama3_8b` and `local_models/llama3_1b`, and place plain WikiText training text at `data/wiki/train.txt`. Then run:

```bash
python scripts/run_llama_rl_dpd.py
```

LLaMA paths can be overridden with `RLDPD_MODEL_ROOT`, `RLDPD_OUTPUT_ROOT`, and `RLDPD_LLAMA_EXPERIMENT`. The LLaMA teacher is loaded in 8-bit mode, so `bitsandbytes` and `accelerate` are required.

## Results included in this repository

`results/` contains lightweight JSON and CSV artifacts for the reported runs, including search rates, final summaries, baseline comparisons, and ablation outputs. Model weights, optimizer states, training caches, and tokenizer copies inside `final_student_model/` are intentionally excluded.

## Notes

- Experiment seeds and hyperparameters are stored in `configs/config.py` and `llama_rldpd/config.py`.
- `scripts/run_baseline.py` evaluates the comparison methods, while `scripts/run_baseline_compactlm.py` is the standalone CompactLM baseline entry.
- CodeBLEU and pass@1 are not implemented in this repository; BLEU is the implemented code-generation metric path.
- The manuscript is under review. Citation information will be updated after publication.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
