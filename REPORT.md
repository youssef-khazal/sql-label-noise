# Training on wrong answers: label noise and silent errors in a small text-to-SQL model

Follow-up to [sql-agent-reliability](../sql-agent-reliability) (link to update at publication), which measured how
often a small local model answers database questions wrongly without any warning.

## Summary

BIRD, the most used text-to-SQL benchmark, has wrong reference answers in its training set. Experts checked 2,462
of its training questions and corrected about 60% of them (BIRD-Platinum, ReViSQL, arXiv 2603.20004), keeping
both versions. That allows a controlled comparison on a laptop GPU: fine-tune the same small model (Qwen3-4B,
QLoRA) on the same questions, once with the original answers (B) and once with the corrected ones (C), and
measure **how** it fails, not only how often: correct answers, **silent errors** (the query runs and returns a
wrong result) and visible errors (the query fails). Six training runs per arm. A closely related study (Zhu and
Kang, arXiv 2603.16140) ran the same noisy-versus-corrected comparison with reinforcement learning on much larger
models and measured accuracy; this one uses ordinary supervised fine-tuning of a small model and measures silent
errors and warning signals. Plans and predictions were committed to git before the runs they concern.

1. **Corrected training answers reduce silent errors.** On all 497 evaluation questions (corrected answer key),
   C makes **5.0 points fewer silent errors** than B (28.4% vs 33.4% of questions over development and test;
   95% interval including run-to-run variation -8.6 to -1.6; lower on 10 of 11 databases; all six C runs below
   all six B runs, one-sided p = 1/924). It holds on the 372 questions whose wording the experts did not change
   (-4.4, interval -8.2 to -0.6). On the 5 test databases alone the difference is -3.9 (-8.6 to +0.7):
   suggestive. **Accuracy does not differ measurably** (+2.6 points, -0.9 to +6.1): the corrected labels
   change how the model fails more than how often.
2. **Not only correctness.** The corrected labels also differ in SQL style. A control arm E (corrected labels only
   where they change the result) splits the effect roughly in half between the result-changing corrections
   (E minus B: -2.7) and the style-only rewrites (C minus E: -2.3); neither half is clear on its own.
3. **The usual answer key hides it.** Scored with BIRD's original answer key, the silent-error difference
   disappears (-1.0, -4.6 to +2.4) and B looks 2.4 points more accurate than C. The gap between the two keys is
   5.0 points larger for B (2.2 to 7.9), mostly on the questions the experts reworded (+10.9); on questions with
   unchanged wording, where only the reference changes, it is +3.0 (0.4 to 5.9).
4. **More noisy data buys accuracy, not fewer silent errors.** Training on all 8,580 original BIRD Train answers
   (D, three runs; four times the data and the steps) gives the highest accuracy of the 4B models but 7.4 points
   more silent errors than C (development and test; 3.6 to 11.2), and a confident model again. OmniSQL-7B
   (2.5 million training examples) has the same profile.
5. **Fine-tuning helps a lot, and the warning signals survive it.** C is 12.1 points more accurate than the
   untrained 4B and 9.3 points less often silently wrong (development and test). Against the previous project's
   models: 10.9 points fewer silent errors than Qwen3-8B answering once, and level with its untrained
   Qwen2.5-Coder 7B (both 26.8% on the test databases, corrected key; the code model is more accurate). The
   abstention checker works as well after fine-tuning (test AUROC 0.81-0.83).

Predictions: 14 main (5 held, 8 failed, 1 mixed), 9 for the first extension (5 held, 4 failed), 7 after the audit
(5 held, 2 failed). Most failures share one cause: I expected fine-tuning to make the model confidently wrong, and
for B and C it did not.

## 1. Terms

- **Text-to-SQL:** turning a question in plain language into a SQL query on a database.
- **Correct / silent error / visible error** (as in the previous project): the query's result equals the
  reference query's result (sets of rows, decimals rounded to 6 places) / the query runs and returns something
  else / the query fails to run or no query is produced.
- **Label noise:** wrong reference answers in training data. Here the "noisy" labels are BIRD's original
  queries, the "clean" labels the experts' corrections.
- **Fine-tuning, LoRA, QLoRA:** continuing the training of a model on new examples; LoRA trains small added
  matrices instead of all weights; QLoRA does so on a 4-bit compressed copy of the model.
- **Answer key:** the reference queries used to score answers. **Original key:** BIRD Mini-Dev's own.
  **Corrected key:** Arcwise-Plat-SQL (Jin et al., arXiv 2601.08778), which fixes 180 of its 498 references and
  rewords 125 questions or hints.
- **Checker / abstention:** a logistic regression on 21 signals (agreement of five further attempts, the
  model's verdict on its own answer, shape of result and query) that estimates whether an answer is right.
  **AUROC:** how well a score separates right from wrong answers (0.5 chance, 1.0 perfect). **Confidently
  wrong:** a silent error where all five attempts agree with the answer and the model's verdict approves it.
- **Development / test databases:** the previous project's split: 6 databases (266 questions) on which the
  checkers are fitted, 5 (231 scorable questions) judged once.
- **Interval** (unless stated): 95% two-level bootstrap, resampling the training runs of each arm and then the
  questions (`scripts/stats_runs.py`).

## 2. Design

| Model | Training | Runs |
|---|---|---|
| A | Qwen3-4B, no training | 1 |
| B | 1,976 BIRD-Platinum questions, **original** question, hint and query | 6 (seeds 3407, 1, 2, 3, 4, 5) |
| C | the **same** 1,976 questions, **corrected** question, hint and query | 6 |
| E | B, with the corrected triple only where the two queries give different results (739 questions) | 3 |
| D | all of BIRD Train, original labels (8,580 questions; B's are a subset) | 3 |
| OmniSQL-7B | released model, 2.5M synthetic examples plus Spider and BIRD | 1 |
| 8B, Coder 7B | Qwen3-8B and Qwen2.5-Coder 7B, no training (stored results of the previous project) | 1 |

Whole triples are used for B and C because the experts also rewrote 26% of the questions and 18% of the hints:
an original question with a corrected query would be incoherent. Runs 1-3 of B and C were planned first; runs 4-6
and E were added after the audit, with their own plan and predictions committed before they ran
(`docs/extension2_plan.md`). D2 and D3 were added after D1's results (`docs/runs.md`).

## 3. Data

**BIRD-Platinum** (`data/raw/bird_platinum/`, not redistributed): `bird-verified-train.json` (2,064) and
`bird-verified-val.json` (398) from github.com/uiuc-kang-lab/ReViSQL (commit 9fac371), 2,462 questions on 69 BIRD
Train databases, each with the experts' version and the original. Checked here (`data/labels_check.jsonl`):
- the experts changed the query of 1,283 questions (52.1%), the question of 644 (26.2%), the hint of 449 (18.2%),
  at least one in 1,489 (60.5%); every original matches BIRD Train;
- run on their databases, 41 original queries fail and 0 corrected ones; 82 original queries return no rows, 3
  corrected ones; in 353 of the changed queries both versions return the same result (style-only rewrites). **The
  two label sets give different results on 930 questions (37.8%).**
- the labels also differ in style: in the training part, `T1`/`T2` table aliases appear in 76.7% of original
  queries and 54.4% of corrected ones; common table expressions (`WITH`) in 0.0% and 7.5%.

**Held out:** BIRD-Platinum's validation part (374 questions after the exclusion below), never trained on.
**Excluded:** `works_cycles` (schema about 15,000 tokens, beyond the 8,192-token limit; 112 questions).
**Training:** 1,976 questions on 68 databases; 739 (37.4%) have different results in the two versions.

**Prompt:** the previous project's one-shot prompt, copied unchanged (`src/prompt.py`); answers as JSON
`{"sql": ...}`, joined onto one line with comments removed (a joining bug that cut 5 queries was found by running
every query, and fixed before training). **Evaluation:** BIRD Mini-Dev (2024 SQLite release); BIRD Train and
Mini-Dev share no database.

## 4. Training and serving

- **QLoRA** with Unsloth 2026.11.5 on `unsloth/Qwen3-4B` (4-bit NF4): rank 16, alpha 16, all attention and MLP
  projections (33,030,144 trainable numbers, 0.81%), learning rate 2e-4 (cosine, 5% warmup), effective batch
  16, 2 epochs (248 steps; D: 1,074), 8-bit AdamW, loss on the answer tokens only, reasoning off. Fixed before
  any run and not tuned. About 3.1 hours per run of B, C or E and 12-14 hours per run of D on an RTX 4060 Laptop
  GPU (8 GB); peak memory 5.2 GB.
- **Serving:** each adapter merged into the 16-bit Qwen3-4B, converted to GGUF Q4_K_M with llama.cpp (b12466),
  loaded in Ollama 0.40.13 with qwen3:8b's template and sampling parameters; A goes through the same path with no
  adapter. **One format difference:** with reasoning off, Ollama's template appends " /no_think" to the question,
  which training did not include. Removing it changed one-shot test accuracy by -1.7 points (B1) and 0.0 (C1)
  (`logs/no_think_check.log`).
- **Conversion check** (`scripts/hf_check.py`, development questions, model as trained vs Ollama model; correct /
  silent / visible of 266): A 83/118/65 vs 85/129/52; B1 105/118/43 vs 103/114/49; C1 110/105/51 vs 105/97/64;
  C2 114/106/46 vs 110/99/57. Accuracy agrees within 2 points; the serving path turns a few silent errors into
  visible ones, for every arm alike (`logs/hf_check.log`).

## 5. Evaluation

The previous project's harness, copied byte for byte (`harness/`, from its commit 27da0dd): for every model, the
one-shot answer, five attempts at temperature 0.7, the model's verdict, the 21 features and the checker; checker
and thresholds fitted on the development databases and committed before any test run (`eccd594` for A, B1-3,
C1-3), then the test databases once, both answer keys. The corrected key keeps stored answers for questions whose
text is unchanged and re-answers reworded ones (`scripts/evaluate.py`, which re-applies the harness's
`prepare_fixed.py` rule for verdicts). The agent (version 2) was run for A, C1 and B1. Statistics
(`scripts/stats_runs.py`): two-level bootstrap (runs, then questions; 4,000 draws), t-intervals on database means,
counts of databases lower / tied / higher, and a permutation test on the ordering of run totals; development and
test pooled as a second view (decided after the first test results; nothing about B or C was chosen on the
development databases).

## 6. Question 1: noisy vs corrected labels

**Test databases, corrected answer key** (mean of runs; `results/summary_test.json`):

| Model | Correct | Silent errors | Visible errors |
|---|---|---|---|
| A: 4B, no training | 35.5% | 35.5% | 29.0% |
| B: original answers (6 runs) | 47.1% | 30.7% | 22.1% |
| C: corrected answers (6 runs) | 48.9% | **26.8%** | 24.3% |
| E: correctness-only control (3 runs) | 45.2% | 28.0% | 26.8% |
| D: 8,580 original answers (3 runs) | 52.7% | 33.0% | 14.3% |
| OmniSQL-7B | 55.8% | 33.3% | 10.8% |
| Qwen3-8B, no training | 41.1% | 39.4% | 19.5% |
| Qwen2.5-Coder 7B, no training | 52.4% | 26.8% | 20.8% |

Development databases, corrected key: A 35.7 / 42.5 / 21.8; B 43.4 / 38.6 / 18.0; C 46.7 / 32.6 / 20.7; E 45.5 /
36.0 / 18.6; D 47.1 / 41.1 / 11.8 (`results/summary_dev.json`).

**C minus B, corrected key** (`results/stats_runs.json`):

| | Development + test (497) | Test only (231) | Unchanged wording, dev + test (372) |
|---|---|---|---|
| Correct | +2.6 (-0.9 to +6.1) | +1.7 (-3.0 to +6.6) | +1.1 (-2.6 to +4.7) |
| Silent errors | **-5.0 (-8.6 to -1.6)** | -3.9 (-8.6 to +0.7) | **-4.4 (-8.2 to -0.6)** |
| Visible errors | +2.4 (-0.6 to +5.6) | +2.2 (-2.7 to +6.7) | +3.3 (-0.1 to +6.6) |

Silent errors, development and test: t-interval on the 11 database means -8.4 to -1.6; lower on 10 databases,
higher on 1; run totals: B 192, 183, 168, 168, 168, 164; C 155, 146, 150, 151, 140, 151 silent errors (all six C
below all six B; one-sided permutation p = 1/924). Test only: lower on 4 of 5 databases.

**Reading.** Training on the corrected answers lowers silent errors by about 5 points over all questions, with
no measurable change in accuracy (an accuracy gain of up to about 6 points is not excluded). The pre-registered
test databases alone show the same direction but cannot exclude zero once run-to-run variation is counted; the
result rests on all 497 questions. The earlier version of this report, with three runs per arm and intervals over
questions only, overstated the test-only result (audit, `docs/audit_2026-11.md`).

**Correctness or style (control arm E).** E keeps B's labels except on the 739 questions where the corrected
query changes the result. Development and test, corrected key: E minus B silent -2.7 (-6.8 to +1.3), C minus E
-2.3 (-5.7 to +0.7). The result-changing corrections and the style-only rewrites each account for about half of
the effect, and neither is clear alone. Since most of the style difference comes with the result-changing
corrections (aliases in training labels: B 76.7%, E 57.6%, C 54.4%), style and correctness cannot be fully
separated with these data. "Noisy labels make errors quieter" is therefore a statement about these label sets as
a whole, not about correctness alone.

**Why visible errors stay high.** The fine-tuned models write BIRD's `T1`, `T2` aliases (83% of B's test queries,
67% of C's, 82% of D's; 0% for A and the 8B) and often attach a column to the wrong alias (`no such column:
T2.driverId`): 212 of B's 307 visible errors on the test databases (six runs), 195 of C's 337, 69 of D's 99.

## 7. The answer key hides it

Scored with BIRD's original key, C minus B: correct -2.4 (-5.4 to +0.6), silent -1.0 (-4.6 to +2.4)
(development and test). The silent-error advantage of C appears only when answers are scored against corrected
references. Gap = accuracy on the original key minus accuracy on the corrected key, B minus C:

| | All | Unchanged wording | Reworded |
|---|---|---|---|
| Development + test | **5.0 (2.2 to 7.9)** | 3.0 (0.4 to 5.9), n = 372 | 10.9 (3.3 to 18.8), n = 125 |
| Test only | 4.0 (0.1 to 8.1) | 2.0 (-1.2 to 5.6), n = 179 | 10.9 (-1.9 to 24.7), n = 52 |

Two effects combine. Where only the reference changes, B is favoured by the original key by about 3 points:
it gives the answers BIRD's original annotators gave. Where the experts also reworded the question, the effect is
much larger: C, trained on the experts' wording, does much better on the experts' rewordings, and B on BIRD's.
So BIRD's original key rewards training on BIRD's original questions **and** answers. Someone comparing the two
training sets with the usual benchmark would prefer the noisy one. The same lesson (the answer key changes the
conclusion) is in the previous project and in "Certified Against Which Oracle?" (arXiv 2609.25938).

## 8. Question 2: warning signals after fine-tuning

Test databases, corrected key (agreement and verdict measured on answers that ran):

| | All five attempts agree | AUROC, agreement | AUROC, verdict | Verdict approves | Confidently wrong (% of silent) | Checker AUROC (frozen) |
|---|---|---|---|---|---|---|
| A | 70.1% | 0.64 | 0.70 | 50.0% | 24.4% | 0.83 |
| B (6) | 39.7% | 0.77 | 0.69 | 43.7% | 6.4% | 0.81 |
| C (6) | 32.0% | 0.80 | 0.70 | 61.0% | 5.2% | 0.83 |
| E (3) | 37.8% | 0.80 | 0.73 | 47.9% | 5.7% | 0.85 |
| D (3) | 55.6% | 0.76 | 0.60 | 87.4% | 25.3% | 0.82 |
| OmniSQL | 52.9% | 0.70 | 0.61 | 85.4% | 29.9% | 0.82 |

- B, C and E become less self-consistent than A, which makes disagreement a better warning (AUROC 0.77-0.80 vs
  0.64), and are rarely confidently wrong (5-6% of silent errors vs 24%). Part of the lower agreement is crashed
  attempts, which count as disagreeing: among answers that ran, 12-18% of the fine-tuned models' attempts crash
  against 6% for A (audit N1).
- The models trained on far more data (D, OmniSQL) are confident again: their verdict approves 85-87% of their
  answers, and a quarter or more of their silent errors are confidently wrong.
- The checker, fitted per model on the development databases and frozen, has test AUROC 0.81-0.85 for every
  model. At its strictest threshold ("answer about 20%"), the error among answers given is 8.5-10.7% for B, C, D and
  E and 13.3% for A; these rest on few answers per run and are rough.

## 9. What the models learned: held-out training questions

The 374 BIRD-Platinum questions never trained on, asked with the experts' wording, scored against both references.
On the 153 whose two references differ (`logs/heldout.log`; 6 original references there fail to run):

| | Matches the original answer | Matches the corrected answer |
|---|---|---|
| A | 19 | 43 |
| C (6 runs) | 25.5 (23-29) | 73.5 (69-77) |
| E (3 runs) | 28.0 (25-31) | 69.7 (68-73) |
| B (6 runs) | 31.7 (28-34) | 49.2 (46-53) |
| D (3 runs) | 39.0 (38-40) | 57.0 (53-61) |

Training on original labels pulls the model toward the annotators' answers, and more of them pulls harder, while
the corrected answer is found far less often than by C. On all 374 held-out questions (corrected reference), C
matches 244.5 on average and B 214.0, about 8 points of accuracy in C's favour on the training distribution; the
corrected wording favours C there. B's loss on these questions against the corrected answers rises during its
second epoch (0.32 to 0.37; B1-B3 end at 0.375, 0.371, 0.367); D1 ends at 0.393; C stays near 0.18.

## 10. Question 3: against the previous project's untrained models

Test databases, corrected key, C (6 runs) minus Qwen3-8B: correct **+7.7** (0.8 to 14.8), silent **-12.6** (-19.2 to
-5.7; all 5 databases); development and test: +5.6 (1.0 to 10.2) and -10.9 (-15.5 to -6.3). In the previous
project, Qwen3-8B reached this level of silent errors (27-29%) only in reasoning mode, which writes long reasoning
before each answer. But its untrained **Qwen2.5-Coder 7B**, answering once, was already there: 52.4% correct and
26.8% silent (test, corrected key), more accurate than C at the same silent-error rate. The previous project
treated the code model's figures as an upper bound, since it writes in BIRD's style and may have seen the
benchmark's conventions. For comparison of scale: a Qwen3-4B trained with reinforcement learning on BIRD-Platinum is
reported at 75.5% on the corrected Mini-Dev key (github.com/ximosss/bird-text2sql-rl, not peer-reviewed); this
project's 45-53% is far from what the model can reach, which is fine for a noise study.

## 11. Extension: more data, a specialist, the agent

**More noisy data (D).** Four times more training questions with original labels, at the same epochs, so also four
times more training steps. Development and test, corrected key, D minus B: correct +4.6 (1.6 to 7.7), silent +2.4
(-1.1 to 5.9), visible -7.0; D minus C: correct +2.0 (-1.8 to 5.7), **silent +7.4 (3.6 to 11.2; 10 of 11
databases)**, visible -9.4. The three D runs agree closely (test silent 32.9, 33.3, 32.9%). **More noisy data and
training buy accuracy, not fewer silent errors.**

**OmniSQL-7B** is the most accurate model answering once (55.8%, test, corrected key), with the fewest visible errors
(10.8%) and 33.3% silent. It was trained to reason and give SQL in a code block, and is run here with JSON output,
no reasoning and qwen2.5-coder's default sampling: its accuracy here is a lower bound; its silent-error rate is
just what it shows in this setup.

**Agent** (version 2 of the previous project, one run each), test databases, corrected key:

| | One-shot correct | Agent correct | Agent silent | Agent visible | No answer |
|---|---|---|---|---|---|
| A | 35.5% | 46.8% | 38.1% | 12.6% | 2.6% |
| C1 | 47.6% | **55.8%** | **25.5%** | 13.9% | 4.8% |
| B1 | 48.1% | 46.3% | 36.4% | 11.3% | 6.1% |

The agent's trial queries catch the alias crashes of section 6: C1 gains 8.2 points; B1 gains nothing.

## 12. Predictions

Registered before the runs they concern: `docs/predictions.md` (commit bbc33e8), `docs/extension_plan.md`
(7c65d93), `docs/extension2_plan.md` (77b6453); judged in `docs/predictions_results.md`. Commit times are local to
the author's machine; the repository was first made public on (date of publication).

- **Main (14): 5 held, 8 failed, 1 mixed** (judged on runs 1-3). Held: fine-tuning helps both arms (P2); B at least
  2 points more silent errors than C (P5); the answer-key gap (P6); C reaches the 8B (P12); runs within 4 points
  (P14). Failed: visible errors at most 8% after training (P1); C more accurate than B by 1 to 7 points (P3);
  fine-tuned models more self-consistent (P7), with a weaker checker (P8), more confidently wrong (P9), a less
  useful verdict (P10); B reproduces annotators 1.5 times as often as corrected answers (P11); C as silently wrong
  as the 8B (P13). Mixed: P4. P5 was registered as a rule on the point estimate, not as a statistical test.
- **Extension (9): 5 held, 4 failed** (judged on D1 as registered).
- **Extension 2 (7): 5 held, 2 failed.** Held: conversion check (PX1), " /no_think" (PX2), six runs: C minus B
  silent at most -3 with an interval excluding 0 on development and test (PX5), test only between -2 and -8 (PX6),
  accuracy within 4 points (PX7). Failed: E at least 3 points below B (PX3: -2.7), E within 2 points of C
  (PX4: 2.3).

The intervals in this report are descriptive and not corrected for the many comparisons made.

## 13. Related work, and what this project adds

- **Zhu and Kang, "Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards"** (arXiv
  2603.16140, 2026; same group as BIRD-Platinum): with reinforcement learning, training on BIRD's real annotation
  errors gave 5-12% lower accuracy than training on clean data. This project finds no measurable accuracy
  difference with supervised fine-tuning of a 4B model; plausible reasons: RL from an execution reward versus
  imitation of the label, model size, and a short fine-tuning on 2,000 examples that mostly teaches format. On the
  reworded questions, C is more accurate than B (+6.9, 0.7 to 13.5).
- **ReViSQL** (Zhu, Jin, Choi, Kang; arXiv 2603.20004): created BIRD-Platinum; RL on it improves Qwen3-235B by
  11-16% over training on BIRD Train. Among other error types, it notes BIRD Train's missing `DISTINCT` in counts, a pattern
  visible here too (walkthrough).
- **Annotation errors in BIRD:** Wretblad et al. (arXiv 2402.12243, 2024) on noise in BIRD's questions and gold
  queries; Jin et al. (PVLDB 19(5), 2026, arXiv 2601.08778; and CIDR 2026, "Text-to-SQL Benchmarks are
  Broken") found high error rates in BIRD and Spider 2.0, corrected Mini-Dev (Arcwise-Plat-SQL) and showed that
  rankings change.
- **Label noise in LLM fine-tuning:** Li and Sen (arXiv 2604.12469, 2026): label noise is the most harmful kind of
  noise in fine-tuning, measured on accuracy. Gekhman et al. (arXiv 2405.05904): fine-tuning on unknown facts
  encourages hallucination.
- **Small text-to-SQL models:** OmniSQL (arXiv 2503.02240), SLM-SQL (arXiv 2507.22478); accuracy only.
- **Confidence and abstention in text-to-SQL:** Somov and Tutubalina (arXiv 2501.09527); "What Predicts
  Correctness in Text-to-SQL?" (arXiv 2607.06799); "Certified Against Which Oracle?" (arXiv 2609.25938).

**What this project adds** (I found no published work measuring these, after a search in November 2026; that is
not proof that none exists): with supervised fine-tuning of a small model on the same questions, corrected labels
change the **kind** of error (fewer silent errors) more than the accuracy; a control arm showing that this mixes
correctness and SQL style; the warning signals of a checker before and after fine-tuning; and the way BIRD's
original key favours training on BIRD's original questions and answers.

## 14. Limits

- One model family (Qwen3), one benchmark family (BIRD), one method (QLoRA, fixed settings), about 2,000 (or 8,600)
  training questions.
- The pre-registered test databases alone (231 questions, 5 databases) do not establish the silent-error
  difference; the result rests on all 497 questions, a pooling decided after the first test results.
- Correctness and style of the labels are confounded (section 6); the control arm splits the effect but cannot
  separate them fully.
- D is four times more data **and** four times more training steps.
- The corrected labels and key are expert work, not perfect truth; both keys are reported.
- Small format differences between training and serving (" /no_think", JSON mode, quantisation) are measured and
  shared by every arm, but they move a few answers between silent and visible errors.
- OmniSQL is judged in a format it was not trained for; the agent was run once per model; D2, D3, B4-B6, C4-C6 and
  E were added after earlier results (each disclosed).
- Strict scoring: an answer with an extra column counts as wrong; in the previous project about a quarter of
  silent errors were of this kind.
- Qwen3 may have seen BIRD questions in pre-training (all 4B models equally). One D training question is identical
  in text to a held-out question, and 17 D queries equal held-out original queries (negligible).
- Not peer-reviewed: no outside expert has checked this work; it was audited before publication (`docs/audit_2026-11.md`).

## 15. Costs

Training: 15 runs of about 3.1 hours (B, C, E) and 3 runs of 12-14 hours (D). Evaluation: about 2.3 hours per
model on the development databases and 2.1 on the test databases, about 1.3 hours per agent run, 30 minutes per
held-out check. In all, roughly 190 hours of GPU time over two weeks, on an RTX 4060 Laptop GPU.

## 16. Reproduce

See `README.md`. Every number in this report is in `results/summary_dev.json`, `results/summary_test.json`,
`results/stats_runs.json`, `results/stats.json`, `logs/heldout.log`, `logs/hf_check.log`, `logs/no_think_check.log`,
the training logs `logs/<run>.log`, or the per-question result files `harness/results/*.jsonl`;
`scripts/check_numbers.py` recomputes the headline values from the raw files. `docs/runs.md` lists every run and
every change to the plan with its date.

## Data and licences

BIRD and BIRD Mini-Dev (CC BY-SA 4.0); Arcwise-Plat-SQL (CC BY-SA 4.0); BIRD-Platinum (ReViSQL repository, no
licence file: used for training and evaluation only, not redistributed; `data/labels_check.jsonl` and
`harness/results/heldout_*.jsonl` record which of its questions were changed, without their text); OmniSQL-7B and
Qwen3-4B (Apache-2.0). Result files that contain benchmark questions or queries are shared under CC BY-SA 4.0
(`DATA_LICENSE.md`). Trained weights are not published.
