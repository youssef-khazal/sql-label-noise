# Training on wrong answers: label noise and silent errors in a small text-to-SQL model

Youssef Khazal, November 2026. Follow-up to
[sql-agent-reliability](../sql-agent-reliability), which measured how often a small local model answers
database questions wrongly without any warning.

## Summary

BIRD, the most used text-to-SQL benchmark, has wrong reference answers in its training set: an expert audit
of 2,462 of its training questions corrected the reference query of 52% of them (ReViSQL, arXiv 2603.20004).
The experts published both versions. This made a controlled experiment possible on a laptop GPU: fine-tune
the same small model (Qwen3-4B, QLoRA) on the same questions, once with the original answers (B) and once
with the corrected ones (C), three training runs each, and measure what changes on the previous project's
audited evaluation. Predictions were committed to git before any fine-tuned model was evaluated.

1. **Noisy training answers make errors quieter, not more frequent.** On the test databases (corrected answer
   key), B and C are equally accurate (46.6% and 46.8%), but B gives **4.8 points more silent errors**
   (31.9% vs 27.1%; 95% CI 0.3 to 9.2; all 9 pairs of training runs agree) and C correspondingly more
   visible ones. On development and test together the gap is 6.2 points (CI 3.0 to 9.5, 10 of 11 databases).
2. **The benchmark's own answer key hides this.** Scored with BIRD's original key, the model trained on
   original answers looks 3.8 points *more* accurate than the one trained on corrected answers. B gains
   3.9 points relative to C when moving from the corrected to the original key (CI 0.3 to 7.6; 10 of 11
   databases): it has learned the annotators' habits, mistakes included.
3. **More noisy data buys accuracy, not trust.** Training on all of BIRD's 8,580 original answers (D, three
   runs) raises accuracy to 52.7% but leaves silent errors at 33.0%, **5.9 points above C** (CI 1.2 to 10.7;
   all 9 run pairs), and makes the model confident again. OmniSQL-7B, trained on 2.5 million examples, has
   the same profile (55.8% correct, 33.3% silent).
4. **A fine-tuned 4B answering once matches the 8B reasoning at length.** In the previous project, tools and
   an agent did not lower Qwen3-8B's silent errors (about 40%); only reasoning mode did, to 27-29% on the
   corrected key, at the cost of much longer answers. A 4B fine-tuned on clean labels (C) reaches 27.1%
   answering once without reasoning (12.3 points fewer than the 8B's one-shot answer, all 5 test databases).
   With the previous project's agent, C1 reaches 55.8% correct and 25.5% silent errors, the best of every
   setup measured here.
5. **The warning signals survive fine-tuning.** The checker that decides when to abstain is as good for B
   and C (test AUROC 0.81 to 0.83) as for the untrained model (0.81 and 0.83). The fine-tuned models become *less*
   self-consistent, and "confidently wrong" answers fall from about 24% of silent errors to about 4%,
   except for the models trained on much more data (D: 25%, OmniSQL: 30%).

Of 14 predictions registered before the main runs, 5 held, 8 failed and 1 was mixed; of 9 registered before
the extension, 5 held and 4 failed. Most failures share one cause: I expected fine-tuning to make the model
confidently wrong, and for B and C it did not (section 12).

## 1. Terms

- **Text-to-SQL:** turning a question in plain language into a SQL query on a database.
- **Correct / silent error / visible error** (as in the previous project): the query's result equals the
  reference query's result (sets of rows, decimals rounded to 6 places) / the query runs and returns
  something else, with nothing to warn the user / the query fails to run or no query is produced.
- **Label noise:** wrong reference answers in training data. Here the "noisy" labels are BIRD's original
  queries and the "clean" labels the experts' corrections (BIRD-Platinum).
- **Fine-tuning, LoRA, QLoRA:** continuing the training of a model on new examples; LoRA trains small added
  matrices instead of all weights; QLoRA does so on a 4-bit compressed copy of the model, so a 4B model fits
  in 8 GB of GPU memory.
- **Answer key:** the reference queries used to score answers. **Original key:** BIRD Mini-Dev's own.
  **Corrected key:** Arcwise-Plat-SQL (Jin et al., arXiv 2601.08778), which fixes 180 of its 498 references.
- **Checker / abstention:** a logistic regression on 21 signals (agreement of five further attempts, the
  model's verdict on its own answer, shape of result and query) that estimates whether an answer is right,
  with thresholds that decide when to answer. **AUROC:** how well a score separates right from wrong answers
  (0.5 chance, 1.0 perfect). **Confidently wrong:** a silent error where all five attempts agree with the
  answer and the model's verdict approves it.
- **Development / test databases:** the previous project's split: 6 databases (266 questions) on which
  everything was fitted, 5 (231 scorable questions) judged once.

## 2. Question and design

Does training a small model on wrong answers teach it to be wrong silently? Three questions, from the plan
(`docs/plan.md`, committed before any evaluation):

1. Noisy vs corrected labels: what changes in correct answers, silent errors and visible errors?
2. Do the warning signals still separate right from wrong after fine-tuning?
3. Does a fine-tuned 4B match the untrained 8B of the previous project, and with more or fewer silent errors?

| Model | Training | Runs |
|---|---|---|
| A | Qwen3-4B, no training | 1 |
| B | 1,976 BIRD-Platinum questions, **original** question, hint and query | 3 (seeds 3407, 1, 2) |
| C | the **same** 1,976 questions, **corrected** question, hint and query | 3 |
| D | all of BIRD Train, original labels (8,580 questions; B's are a subset) | 3 (D2, D3 added after D1's results) |
| OmniSQL-7B | released model, 2.5M synthetic examples plus Spider and BIRD | 1 |
| 8B | Qwen3-8B, no training (stored results of the previous project) | 1 |

Only the labels differ between B and C. Whole triples are used because the experts also rewrote 26% of the
questions and 18% of the hints: an original question paired with a corrected query would be incoherent.

## 3. Data

**BIRD-Platinum** (`data/raw/bird_platinum/`, not redistributed): `bird-verified-train.json` (2,064) and
`bird-verified-val.json` (398) from github.com/uiuc-kang-lab/ReViSQL (commit 9fac371), 2,462 questions on
69 BIRD Train databases, each with the experts' version and the original. Checked here
(`data/labels_check.jsonl`):
- the experts changed the query of 1,283 questions (52.1%), the question of 644 (26.2%), the hint of 449
  (18.2%), at least one of them in 1,489 (60.5%), matching the paper; every original matches BIRD Train;
- run on their databases, 41 original queries fail and 0 corrected ones; 82 original queries return no rows,
  3 corrected ones; in 353 of the 1,283 changed queries the two versions return the same result. **The two
  label sets give different results on 930 questions (37.8%)**: that is the real dose of noise, not 61%;
- the repository file labelled "pre-verification" (`bird-plat-2.5k-v1.json`) is 99% identical to the
  corrected queries and was not used.

**Held out:** BIRD-Platinum's own validation part (374 questions after the exclusion below) is never trained
on; it serves to see what each model learned (section 9). **Excluded:** `works_cycles`, whose schema alone is
about 15,000 tokens, beyond the 8,192-token limit (112 questions). **Training:** 1,976 questions on 68
databases, of which 739 (37.4%) have different results in B and C.

**Prompt and answers:** the previous project's one-shot prompt, copied unchanged (`src/prompt.py`): schema
with types, keys and three example values per column, question, hint; the answer is JSON `{"sql": ...}`.
Queries are joined onto one line with comments removed; running every query caught a bug where joining
turned the rest of a query into a comment (5 questions, fixed before training).

**Evaluation:** BIRD Mini-Dev (2024 SQLite release), the previous project's split, both answer keys. BIRD
Train and Mini-Dev share no database.

## 4. Training and serving

- **QLoRA** with Unsloth 2026.11.5 on `unsloth/Qwen3-4B` in 4 bits: rank 16, alpha 16, all attention and
  MLP projections, learning rate 2e-4 (cosine, 5% warmup), effective batch 16, 2 epochs, 8-bit AdamW,
  bf16, loss on the answer only, reasoning off (the same empty `<think></think>` block as at evaluation).
  Fixed before any run and not tuned, so that no arm is favoured (`scripts/train_sft.py`).
- **Cost:** about 3 hours per B or C run, 12 to 14 hours per D run, on an RTX 4060 Laptop GPU (8 GB);
  peak memory 5.2 GB. A 50-step test on the longest examples (7,759 tokens) checked memory first.
- **Serving:** each adapter merged into the 16-bit Qwen3-4B, converted to GGUF Q4_K_M with llama.cpp
  (b12466; the same format as the previous project's Ollama models), loaded in Ollama 0.40.13 with
  qwen3:8b's template and sampling parameters. **A goes through the same conversion with no adapter**, so
  A, B, C and D differ only by training (`scripts/to_ollama.py`).
- **Conversion check** (`scripts/hf_check.py`): the 266 development questions answered by the model as
  trained (4-bit, adapter attached, no merge, no GGUF) and by the Ollama model. A: 83 vs 85 correct, same
  outcome on 180; C1: 110 vs 105, same outcome on 180. The queries often differ in wording (different
  quantisation, Ollama's JSON mode) but accuracy matches.

## 5. Evaluation

The previous project's harness, copied byte for byte (`harness/`, from its commit 5740794): for every model,
the one-shot answer, five further attempts at temperature 0.7, the model's verdict on its answer, the 21
features and the checker; development databases first (checker and thresholds fitted there, committed), then
the test databases once, both answer keys. The corrected key is handled exactly as before: stored answers are
kept for questions whose wording did not change, reworded ones are answered again (`scripts/evaluate.py`).
The agent (version 2, up to 6 steps with value look-ups and trial queries) was run for A, C1 and B1.
Intervals: bootstrap over questions and over whole databases (4,000 resamples; the test half has only 5
databases, so the second is rough); for arms with three runs, the 9 pairs of runs are also compared
(`scripts/stats.py`).

## 6. Question 1: noisy vs corrected labels

**Test databases, corrected answer key** (B, C, D: mean of three runs):

| Model | Correct | Silent errors | Visible errors |
|---|---|---|---|
| A: 4B, no training | 35.5% | 35.5% | 29.0% |
| B: 1,976 original answers | 46.6% | 31.9% | 21.5% |
| C: 1,976 corrected answers | 46.8% | **27.1%** | 26.1% |
| D: 8,580 original answers | 52.7% | 33.0% | 14.3% |
| OmniSQL-7B | 55.8% | 33.3% | 10.8% |
| 8B, no training (previous project) | 41.1% | 39.4% | 19.5% |

**Original answer key:** A 34.6 / 35.5 / 29.9; B 47.8 / 30.3 / 21.9; C 44.0 / 29.1 / 26.8; D 51.4 / 33.6 /
15.0; OmniSQL 51.1 / 38.1 / 10.8; 8B 38.5 / 42.4 / 19.0 (correct / silent / visible, %).

**C minus B, test, corrected key** (`results/stats.json`):

| | Difference | CI over questions | CI over databases | Run pairs, same sign |
|---|---|---|---|---|
| Correct | +0.1 | -4.3 to +4.5 | -3.1 to +4.6 | 3 of 9 |
| Silent errors | **-4.8** | -9.2 to -0.3 | -11.0 to +1.3 | **9 of 9** |
| Visible errors | +4.6 | +0.3 to +9.1 | +0.5 to +9.6 | 7 of 9 |

On development and test together (497 questions, 11 databases; nothing about B or C was chosen on the
development databases): correct +3.0 (-0.2 to 6.2), silent **-6.2** (-9.5 to -3.0; 10 of 11 databases),
visible +3.2 (0.3 to 6.2); all 9 run pairs agree on each.

**Reading.** Corrected labels did not make the model more accurate on the test databases (at most about
3 points on all 497 questions). They changed how it fails: the errors that training on original labels makes
silent, training on corrected labels makes visible. The CI over the 5 test databases alone crosses zero; the
evidence for the silent-error difference rests on its consistency across the 9 run pairs, 4 of 5 test
databases, and 10 of 11 databases overall.

**Why visible errors stay high.** All fine-tuned models write BIRD's `T1`, `T2` table aliases (83% of B's
test queries, 66% of C's, 82% of D's; 0% for A and the 8B) and often attach a column to the wrong alias
(`no such column: T2.driverId`). This one mistake is 108 of B's 149 visible errors on the test databases
(three runs), 99 of C's 181 and 69 of D's 99. Fine-tuning replaced the untrained model's varied errors with
one learned habit.

## 7. The answer key hides it

Gap = (accuracy on the original key) minus (accuracy on the corrected key):

| | Test | Development and test |
|---|---|---|
| B | +1.2 | +0.2 |
| C | -2.7 | -4.8 |
| B minus C | **+3.9** (CI 0.3 to 7.6; databases 1.9 to 6.0) | **+5.0** (2.6 to 7.7; 10 of 11 databases, the 11th 0.0) |

A model trained on BIRD's original answers is scored more favourably by BIRD's original key, because both
were written by the same annotators. On the original key, B looks 3.8 points more accurate than C; on the
corrected key they are equal. **Measured with the noisy benchmark, the noisy training looks better.** This
matches the previous project's finding that the answer key changes conclusions, and "Certified Against
Which Oracle?" (arXiv 2609.25938) for abstention.

## 8. Question 2: warning signals after fine-tuning

Test databases, corrected key (agreement and verdict measured on answers that ran):

| | All five attempts agree | AUROC, agreement alone | AUROC, verdict alone | Verdict approves | Confidently wrong (% of silent errors) | Checker AUROC (frozen) |
|---|---|---|---|---|---|---|
| A | 70.1% | 0.64 | 0.70 | 50.0% | 24.4% | 0.83 |
| B | 38.1% | 0.77 | 0.68 | 35.6% | 4.0% | 0.81 |
| C | 31.7% | 0.79 | 0.69 | 57.0% | 4.4% | 0.82 |
| D | 55.6% | 0.76 | 0.60 | 87.4% | 25.3% | 0.82 |
| OmniSQL | 52.9% | 0.70 | 0.61 | 85.4% | 29.9% | 0.82 |

- B and C become *less* self-consistent than A (their sampled attempts disagree more), which makes
  disagreement a *better* warning (AUROC 0.77 to 0.79 against 0.64), and they are almost never confidently
  wrong. The models trained on far more data (D, OmniSQL) are confident again: their verdict approves
  85 to 87% of their answers, and a quarter or more of their silent errors are confidently wrong.
- The full checker, fitted per model on the development databases and frozen, has the same AUROC on the test
  databases for every model (0.81 to 0.83). At its "answer about 20%" threshold, the error among answers
  given is 10% for B and C (answering 18 to 20% of questions), 11% for D, 13% for A. On the original key:
  A 0.81, B 0.82, C 0.83, D 0.79, OmniSQL 0.77.

## 9. What the models learned: held-out training questions

The 374 BIRD-Platinum questions never trained on, asked with the experts' wording and scored against both
references. On the 153 whose two references give different results:

| | Matches the original (annotators') answer | Matches the corrected answer |
|---|---|---|
| A | 19 | 43 |
| B (three runs) | 34, 32, 28 (mean 31.3) | 50, 53, 46 (49.7) |
| C (three runs) | 29, 26, 23 (26.0) | 71, 72, 77 (73.3) |
| D (three runs) | 39, 38, 40 (39.0) | 57, 61, 53 (57.0) |

Training on original labels pulls the model toward the annotators' answers, and more of them pulls harder
(A 19, C 26, B 31, D 39), while the corrected answer is found far less often than by C. The training logs
show the same: on these questions, B's loss against the original answers falls to 0.15 while its loss against
the corrected ones rises during the second epoch (0.32 to 0.37); D ends at 0.11 and 0.39; C at about 0.19 and
0.18. The prediction that B would match the original answer 1.5 times as often as the corrected one failed:
all models were given the corrected wording, which favours the corrected answer.

## 10. Question 3: a fine-tuned 4B against the untrained 8B

Test databases, corrected key, C minus 8B: correct +5.6 (CI -1.2 to 12.4), **silent errors -12.3** (-19.2
to -5.2; all 5 databases), visible +6.6. Original key: +5.5, **-13.3** (-20.2 to -6.2), +7.8. Three hours
of QLoRA on 2,000 clean examples give a model half the size of the 8B that is at least as accurate and
silently wrong a third less often. For comparison with the previous project's other setups: its agent
(original key) was 47.6% correct and 42.0% silent, against 44.0 to 47.8% and 29 to 30% for the fine-tuned 4B
answering once; its reasoning mode brought the 8B's silent errors to 27-29% on the corrected key, the same
level as C without reasoning.

## 11. Extension: more data, a specialist, the agent

**More noisy data (D).** Four times more training questions with original labels: +6.1 points of accuracy
over B (CI 2.3 to 9.8; 9 of 9 run pairs), mostly by turning visible errors into answers (visible -7.2), and
silent errors unchanged (+1.2, CI -3.0 to 5.2). Against C: +5.9 correct and **+5.9 silent errors** (CI 1.2 to
10.7; databases 1.4 to 9.6; 9 of 9 run pairs). D2 and D3 were added after D1's results to see whether D1 was
a lucky run (`docs/runs.md`); the three runs agree closely (silent errors 32.9, 33.3, 32.9%; correct 54.1,
52.8, 51.1%). **Accuracy can be bought with more noisy data; fewer silent errors cannot.**

**OmniSQL-7B**, the heavily trained specialist, is the most accurate model answering once (55.8%) with
the fewest visible errors (10.8%), and as silently wrong as D (33.3%). It was trained to reason and then
give SQL in a code block; here it must answer in JSON without reasoning, so these are lower bounds for it.

**Agent** (version 2 of the previous project), test databases, corrected key:

| | One-shot correct | Agent correct | Agent silent | Agent visible | Agent no answer |
|---|---|---|---|---|---|
| A | 35.5% | 46.8% | 38.1% | 12.6% | 2.6% |
| C1 | 47.6% | **55.8%** | **25.5%** | 13.9% | 4.8% |
| B1 | 48.1% | 46.3% | 36.4% | 11.3% | 6.1% |

The agent's trial queries catch the alias mistakes of section 6: C1 gains 8.2 points and is the best setup
measured on both counts. B1 gains nothing (-1.7 points). One run each, so this comparison is indicative.

## 12. Predictions

Registered before the runs (`docs/predictions.md`, commit 75627ee; `docs/extension_plan.md`, commit
d20f005), judged in `docs/predictions_results.md`.

- **Main (14): 5 held, 8 failed, 1 mixed.** Held: fine-tuning helps both arms by at least 4 to 8 points (P2);
  B has at least 2 points more silent errors than C (P5); the answer-key alignment (P6); C reaches the 8B
  (P12); runs of an arm within 4 points (P14). Failed: fine-tuned visible errors at most 8% (P1); C more
  accurate than B by 1 to 7 points (P3); fine-tuned models more self-consistent (P7), with a weaker checker
  (P8), more confidently wrong (P9), a less useful verdict (P10); B reproduces the annotators' answer 1.5
  times as often as the corrected one (P11); C as silently wrong as the 8B (P13). Mixed: silent errors fall
  less than visible ones (P4: true for B, not for C).
- **Extension (9): 5 held, 4 failed.** Held: D more accurate than B (PD1), more silently wrong than C (PD2),
  closer to the annotators on held-out questions (PD4), fewer visible errors (PD5); the agent helps A more than
  B1 and C1 (PA1). Failed: D more aligned with the original key than B (PD3); OmniSQL below C (PO1) and
  aligned with the original key (PO2); fine-tuned agents fail visibly more often (PA2).

The pessimistic picture behind P1 and P7 to P10 (fine-tuning trades visible errors for confident silent ones)
was wrong for B and C and partly right for D and OmniSQL.

## 13. Related work, and what this project adds

- **ReViSQL** (Zhu, Jin, Choi, Kang; arXiv 2603.20004) created BIRD-Platinum and showed that reinforcement
  learning on it improves a 235B model by 11 to 16% over training on BIRD Train. Accuracy only, very large
  models. **Arcwise-Plat-SQL / "Pervasive annotation errors"** (Jin et al., arXiv 2601.08778) corrected
  Mini-Dev and showed that leaderboard rankings change.
- **OmniSQL** (Li et al., arXiv 2503.02240) and **SLM-SQL** (arXiv 2507.22478) train small and mid-size
  text-to-SQL models on large synthetic sets; accuracy only.
- **Confidence and abstention in text-to-SQL:** Somov and Tutubalina (arXiv 2501.09527; fine-tuned models
  poorly calibrated under distribution shift); "What Predicts Correctness in Text-to-SQL?" (arXiv
  2607.06799); "Certified Against Which Oracle?" (arXiv 2609.25938; the answer key changes measured risk).
- **Fine-tuning and hallucination:** Gekhman et al. (arXiv 2405.05904): fine-tuning on facts a model does not
  know encourages hallucination.

**What this project adds:** a controlled comparison of noisy and corrected labels on the *same* questions
for a small model, measured by silent and visible errors and warning signals rather than accuracy alone; the
finding that label noise changes *how* the model fails more than *how often*; and the demonstration that the
noisy benchmark rewards the noisy training. I found no published work measuring these; this rests on a
search done in November 2026 and should be read as "not found", not "does not exist".

## 14. Limits

- One model family (Qwen3), one benchmark family (BIRD), one fine-tuning method (QLoRA with fixed settings),
  about 2,000 (or 8,600) training questions.
- 231 test questions on 5 databases: intervals over whole databases are wide, and the silent-error difference
  between B and C crosses zero on them; it rests on consistency across runs and databases.
- B and C differ by about 38% of their answers plus some rewording: this measures this dose of noise.
- The corrected labels and the corrected key are expert work, not perfect truth. Both keys are reported.
- OmniSQL is judged in a format it was not trained for; the agent was run once per model; D2 and D3 were added
  after D1's results.
- Qwen3 may have seen BIRD questions in pre-training; this affects all 4B models equally.
- "Silent error" uses BIRD's strict rule: an answer with an extra column counts as wrong. The previous project
  found that about a quarter of silent errors are of this kind (extra columns, rounding).
- Not reviewed by a human expert in text-to-SQL; audited before publication.

## 15. Costs

Training: 6 runs of about 3 hours (B, C) and 3 runs of 12 to 14 hours (D), on an RTX 4060 Laptop GPU.
Evaluation: about 2.2 hours per model on the development databases and 2.1 on the test databases (one-shot,
five attempts, verdicts, both keys), about 1.3 hours per agent run, 30 minutes per held-out check. In all,
roughly 120 hours of GPU time over ten days.

## 16. Reproduce

See `README.md`. Every number in this report is in `results/summary_dev.json`, `results/summary_test.json`,
`results/stats.json`, `logs/heldout.log`, `logs/hf_check.log`, the training logs `logs/<run>.log`, or the
per-question result files `harness/results/*.jsonl`. `docs/runs.md` lists every run and every change to
the plan with its date.

## Data and licences

BIRD and BIRD Mini-Dev (CC BY-SA 4.0); Arcwise-Plat-SQL (CC BY-SA 4.0); BIRD-Platinum (ReViSQL repository,
no licence file: used for training only, not redistributed); OmniSQL-7B (Apache-2.0); Qwen3-4B (Apache-2.0).
Result files that contain benchmark questions or queries are derived from CC BY-SA 4.0 data and shared under
the same licence (`DATA_LICENSE.md`). Trained weights are not published.
