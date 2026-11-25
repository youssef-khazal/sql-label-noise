# Training on wrong answers makes a model's mistakes quieter

**Does fine-tuning a small text-to-SQL model on wrong reference answers teach it to be wrong without warning?**
BIRD's training set has many wrong reference queries; experts corrected 2,462 of its questions and released
both versions (BIRD-Platinum). This project fine-tunes the same small model (Qwen3-4B, QLoRA, on a laptop GPU)
on the same questions with the original answers and with the corrected ones, three runs each, and measures the
result on an audited evaluation: correct answers, **silent errors** (the query runs and returns a wrong result)
and visible errors (the query fails), and whether a checker can still tell right from wrong.

Follow-up to [sql-agent-reliability](../sql-agent-reliability) (link to update at publication), which measured silent errors of untrained local models.
Full write-up: [REPORT.md](REPORT.md).

## Results (test databases, corrected answer key)

| Model | Correct | Silent errors | Visible errors |
|---|---|---|---|
| Qwen3-4B, no training | 35.5% | 35.5% | 29.0% |
| 4B trained on 1,976 **original** BIRD answers (3 runs) | 46.6% | 31.9% | 21.5% |
| 4B trained on the **same** 1,976 questions, **corrected** answers (3 runs) | 46.8% | **27.1%** | 26.1% |
| 4B trained on 8,580 original BIRD answers (3 runs) | 52.7% | 33.0% | 14.3% |
| OmniSQL-7B (2.5M training examples) | 55.8% | 33.3% | 10.8% |
| Qwen3-8B, no training (previous project) | 41.1% | 39.4% | 19.5% |
| 4B trained on corrected answers + agent (1 run) | **55.8%** | **25.5%** | 13.9% |

- **Noisy labels change how the model fails, not how often.** Same accuracy, but 4.8 points more silent
  errors with the original answers (95% CI 0.3 to 9.2; all 9 pairs of runs agree; 6.2 points on all 497
  questions, 10 of 11 databases).
- **The noisy benchmark rewards the noisy training.** Scored with BIRD's own answer key, the model trained on
  original answers looks 3.8 points *more* accurate.
- **More noisy data buys accuracy, not fewer silent errors:** four times more original answers gives +6 points
  of accuracy and 5.9 points more silent errors than the corrected set, and the model becomes confident again.
- **A 4B trained for 3 hours on 2,000 clean examples is silently wrong 12 points less often than the untrained
  8B**, as low as the 8B only got by reasoning at length.
- **The warning signals survive:** the abstention checker is as good after fine-tuning (AUROC 0.81 to 0.83).

Every number comes from the result files; predictions were committed to git before the runs
([docs/predictions.md](docs/predictions.md); judged in [docs/predictions_results.md](docs/predictions_results.md):
10 held, 12 failed, 1 mixed). Limits: one model family, one benchmark, 231 test questions on 5 databases
(REPORT section 14).

## How it was done

1. **Data** (`scripts/build_data.py`): BIRD-Platinum's original and corrected versions of each question, in the
   previous project's one-shot prompt; every query run on its database (41 original queries fail, 0 corrected).
2. **Training** (`scripts/train_sft.py`, `train_all.py`): QLoRA with Unsloth, fixed settings, about 3 hours per
   run on an RTX 4060 Laptop GPU (8 GB).
3. **Serving** (`scripts/to_ollama.py`): adapter merged, GGUF Q4_K_M with llama.cpp, Ollama; the untrained model
   goes through the same path. Checked against the model as trained (`scripts/hf_check.py`).
4. **Evaluation** (`scripts/evaluate.py`): the previous project's harness, copied unchanged into `harness/`:
   one-shot answers, five attempts, self-verdict, checker fitted on 6 development databases and frozen, then the
   5 test databases once, on both answer keys.
5. **Analysis**: `scripts/summary.py`, `scripts/stats.py` (bootstrap over questions and databases, run pairs),
   `scripts/run_heldout.py` (what the models learned, on 374 held-out training questions).

## Reproduce

Windows, Python 3.12 (conda environment), NVIDIA GPU with 8 GB, [Ollama](https://ollama.com) 0.40.13.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/check_env.py
# data: BIRD train.zip (https://bird-bench.github.io) unpacked in data/raw/train/; BIRD-Platinum's
# bird-verified-train.json and -val.json in data/raw/bird_platinum/; BIRD Mini-Dev and Arcwise-Plat-SQL in
# harness/data/raw/ (see harness/SOURCE.md)
python scripts/build_data.py
python scripts/train_all.py                       # B1-B3, C1-C3
python scripts/build_full.py                      # D
python scripts/train_sft.py --data data/train_D_bird_full.jsonl --run D1 --seed 3407 --save-steps 50
python scripts/setup_llamacpp.py
ollama show qwen3:8b --modelfile > configs/qwen3_8b.modelfile
python scripts/to_ollama.py A B1 B2 B3 C1 C2 C3 D1
python scripts/evaluate.py --split dev A B1 B2 B3 C1 C2 C3 D1
python scripts/evaluate.py --split test A B1 B2 B3 C1 C2 C3 D1
python scripts/run_heldout.py A B1 B2 B3 C1 C2 C3 D1
python scripts/summary.py test; python scripts/stats.py
```

[docs/runs.md](docs/runs.md) lists every run with its settings and every change to the plan, with its date.

## Repository

| Path | Contents |
|---|---|
| `REPORT.md` | Full write-up |
| `docs/` | Plan, predictions and their results, extension plan, run log |
| `scripts/`, `src/` | Data, training, conversion, evaluation, analysis |
| `harness/` | The previous project's evaluation code (unchanged) and every result file |
| `results/` | Summaries and statistics |
| `logs/` | Every training, conversion and evaluation log |

## Credits and licences

Code: MIT. Benchmark-derived files:
CC BY-SA 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)). BIRD-Platinum (ReViSQL, arXiv 2603.20004) is used but not
redistributed. Trained weights are not published.
