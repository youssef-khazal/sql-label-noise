# Training on wrong answers: label noise and silent errors in a small text-to-SQL model

**Does fine-tuning a small text-to-SQL model on wrong reference answers change how it fails?**
BIRD's training set has many wrong reference queries; experts corrected 2,462 of its questions and released both
versions (BIRD-Platinum). This project fine-tunes the same small model (Qwen3-4B, QLoRA, on a laptop GPU) on the
same questions with the original answers (B) and with the corrected ones (C), six runs each, and measures correct
answers, **silent errors** (the query runs and returns a wrong result), visible errors (the query fails), and
whether a checker can still tell right from wrong.

Follow-up to [sql-agent-reliability](https://github.com/youssef-khazal/sql-agent-reliability), which measured
silent errors of untrained local models. Full write-up: [REPORT.md](REPORT.md).

## Results

**Test databases (231 questions), corrected answer key, mean of runs:**

| Model | Correct | Silent errors | Visible errors |
|---|---|---|---|
| Qwen3-4B, no training | 35.5% | 35.5% | 29.0% |
| B: trained on 1,976 **original** BIRD answers (6 runs) | 47.1% | 30.7% | 22.1% |
| C: the **same** questions, **corrected** answers (6 runs) | 48.9% | **26.8%** | 24.3% |
| E: control, corrected only where the result changes (3 runs) | 45.2% | 28.0% | 26.8% |
| D: 8,580 original BIRD answers (3 runs) | 52.7% | 33.0% | 14.3% |
| OmniSQL-7B (2.5M training examples) | 55.8% | 33.3% | 10.8% |
| Qwen3-8B, no training (previous project) | 41.1% | 39.4% | 19.5% |
| Qwen2.5-Coder 7B, no training (previous project) | 52.4% | 26.8% | 20.8% |
| C1 + agent (1 run) | **55.8%** | **25.5%** | 13.9% |

![Silent errors and correct answers for each training run, on all 497 evaluation questions: the six runs trained on expert-corrected answers all have fewer silent errors than the six runs trained on the original answers, while accuracy overlaps](docs/images/label_noise_runs.png)

- **Corrected training answers mean fewer silent errors, at no measurable cost or gain in accuracy.** Over all
  497 evaluation questions, C makes 5.0 points fewer silent errors than B (95% interval including run-to-run
  variation: 1.6 to 8.6; 10 of 11 databases; all six C runs below all six B runs); 4.4 points on the questions
  whose wording is unchanged. On the 5 test databases alone: 3.9 points (-0.7 to 8.6), suggestive only.
  Accuracy: +2.6 points (-0.9 to +6.1).
- **It is not only correctness.** The corrected labels also differ in SQL style; the control arm E puts about half
  of the effect on the result-changing corrections and half on style-only rewrites, neither clear alone.
- **The usual benchmark hides it.** With BIRD's own answer key the silent-error difference disappears and B looks
  more accurate: BIRD's key favours training on BIRD's original questions and answers.
- **More noisy data buys accuracy, not fewer silent errors.** D (four times the data and steps) is the most
  accurate 4B, with 7.4 points more silent errors than C, and confident again; OmniSQL-7B has the same profile.
- **Fine-tuning helps and the warning signals survive.** C is 10.9 points less often silently wrong than the
  untrained 8B (all questions), level with the untrained code model of the previous project, and the abstention
  checker works as well after fine-tuning (test AUROC 0.81-0.85).

A closely related study (Zhu and Kang, arXiv 2603.16140) found 5-12% lower accuracy from BIRD's noisy labels with
reinforcement learning on larger models; this project uses supervised fine-tuning of a 4B model and measures the
kind of error. Predictions were committed to git before the runs ([docs/predictions_results.md](docs/predictions_results.md):
30 in three rounds, 15 held, 14 failed, 1 mixed). Limits: one model family, one benchmark, fixed training settings;
the result rests on all 497 questions, not on the 231 test questions alone (REPORT section 14).

## How it was done

1. **Data** (`scripts/build_data.py`, `build_full.py`, `build_control_e.py`): BIRD-Platinum's original and
   corrected versions of each question in the previous project's one-shot prompt; every query run on its
   database (41 original queries fail, 0 corrected).
2. **Training** (`scripts/train_sft.py`, `train_all.py`): QLoRA with Unsloth, fixed settings, about 3 hours per
   run on an RTX 4060 Laptop GPU (8 GB).
3. **Serving** (`scripts/to_ollama.py`): adapter merged, GGUF Q4_K_M with llama.cpp b12466, Ollama; the untrained
   model goes through the same path. Checked against the model as trained (`scripts/hf_check.py`,
   `scripts/no_think_check.py`).
4. **Evaluation** (`scripts/evaluate.py`): the previous project's harness, copied unchanged into `harness/`:
   one-shot answers, five attempts, self-verdict, checker fitted on 6 development databases and frozen, then the
   5 test databases once, on both answer keys.
5. **Analysis**: `scripts/summary.py`, `stats.py`, `stats_runs.py` (bootstrap over runs and questions, database
   t-intervals, run ordering), `run_heldout.py` (374 held-out training questions); `check_numbers.py`
   recomputes the headline numbers from the raw result files; `make_figure.py` draws the figure above.

## Reproduce

Windows, Python 3.12 (conda environment), NVIDIA GPU with 8 GB, [Ollama](https://ollama.com) 0.40.13.
Package versions: `requirements.txt` (torch, Unsloth and Transformers pinned; the others were the versions
Unsloth 2026.11.5 installed).

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/check_env.py
# data: BIRD train.zip (https://bird-bench.github.io) unpacked in data/raw/train/; BIRD-Platinum's
# bird-verified-train.json and -val.json in data/raw/bird_platinum/; BIRD Mini-Dev and Arcwise-Plat-SQL in
# harness/data/raw/ (see harness/SOURCE.md)
python scripts/build_data.py; python scripts/build_full.py; python scripts/build_control_e.py
python scripts/train_all.py                       # B1-B6, C1-C6, E1-E3 (seeds in the script)
python scripts/train_sft.py --data data/train_D_bird_full.jsonl --run D1 --seed 3407 --save-steps 50
python scripts/train_sft.py --data data/train_D_bird_full.jsonl --run D2 --seed 1 --save-steps 50
python scripts/train_sft.py --data data/train_D_bird_full.jsonl --run D3 --seed 2 --save-steps 50
python scripts/setup_llamacpp.py                  # llama.cpp b12466
# configs/qwen3_8b.modelfile is committed: do not regenerate it with a newer Ollama
python scripts/to_ollama.py A B1 B2 B3 B4 B5 B6 C1 C2 C3 C4 C5 C6 E1 E2 E3 D1 D2 D3
python scripts/omnisql_to_ollama.py
python scripts/evaluate.py --split dev  A B1 B2 B3 B4 B5 B6 C1 C2 C3 C4 C5 C6 E1 E2 E3 D1 D2 D3
python scripts/evaluate.py --split test A B1 B2 B3 B4 B5 B6 C1 C2 C3 C4 C5 C6 E1 E2 E3 D1 D2 D3
python scripts/evaluate.py --split dev  --ollama omnisql-7b --tag omnisql
python scripts/evaluate.py --split test --ollama omnisql-7b --tag omnisql
python scripts/evaluate.py --split test --agent A C1 B1
python scripts/run_heldout.py A B1 B2 B3 B4 B5 B6 C1 C2 C3 C4 C5 C6 E1 E2 E3 D1 D2 D3
python scripts/summary.py dev; python scripts/summary.py test; python scripts/stats.py; python scripts/stats_runs.py
python scripts/check_numbers.py
```

Results will differ slightly between GPUs and library versions; [docs/runs.md](docs/runs.md) lists every run with
its settings and every change to the plan, with its date.

## Repository

| Path | Contents |
|---|---|
| `REPORT.md` | Full write-up |
| `docs/` | Plans, predictions and their results, run log, audit |
| `scripts/`, `src/` | Data, training, conversion, evaluation, analysis |
| `harness/` | The previous project's evaluation code (unchanged) and every result file |
| `results/` | Summaries and statistics |
| `logs/` | Every training, conversion and evaluation log |

## Licences

Code: MIT. Benchmark-derived files: CC BY-SA 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)). BIRD-Platinum (ReViSQL,
arXiv 2603.20004) is used but not redistributed. Trained weights are not published.
