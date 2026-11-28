# Plan: does training a small model on wrong answers teach it to be wrong silently?

Written 16 November 2026, before any training run other than a 50-step memory test (below). To be
committed to git before any evaluation of a fine-tuned model. Follow-up to `sql-agent-reliability`
(called "the previous project" below), whose evaluation harness, database split, answer keys and
abstention method are reused unchanged.

## 1. Question

BIRD's training set contains many wrong reference answers. When a small model is fine-tuned on them,
does it only become less accurate, or does it also become **silently** wrong more often, and harder to
catch? Three questions:

1. **Noisy vs corrected labels.** Same model, same questions, same settings; only the answers differ
   (original BIRD vs expert-corrected). What changes in correct answers, silent errors and visible errors?
2. **Warning signals after fine-tuning.** Do the signals the previous project used to decide when to
   abstain (agreement of five attempts, the model's own verdict, a checker combining 21 signals) still
   separate right from wrong after fine-tuning, or does the model become consistently and confidently
   wrong? Does label noise make this worse?
3. **Small trained vs bigger untrained.** Does a fine-tuned 4B model match the untrained 8B of the
   previous project, and with more or fewer silent errors?

Terms are those of the previous project (REPORT section 1): an answer is **correct** when its result equals
the reference result (sets of rows, decimals rounded to 6 places), a **silent error** when the query runs
and its result differs, a **visible error** when no query runs.

## 2. Data

**Training questions: BIRD-Platinum** (ReViSQL, Zhu, Jin, Choi, Kang, arXiv 2603.20004). 2,462 questions
from BIRD Train on 69 databases, each checked by SQL experts over 2-4 rounds. Every row holds both versions:
the corrected question, hint and query, and the original ones. Files `bird-verified-train.json` (2,064) and
`bird-verified-val.json` (398) from github.com/uiuc-kang-lab/ReViSQL, commit `9fac371`.
Checks done on 16 November (`data/labels_check.jsonl`, `logs/build_data.log`):

- The experts changed the query of 1,283 questions (52.1%), the question of 644 (26.2%), the hint of 449
  (18.2%), at least one of the three in 1,489 (60.5%); these match the paper. All 2,462 original queries
  match the repository's separate copy of BIRD Train.
- Running every query on its database: 41 original queries fail, 0 corrected ones; 82 original queries
  return no rows, 3 corrected ones. In 353 of the 1,283 questions whose query was changed, the original and
  corrected queries return the same result. The two versions give different results in 930 questions
  (37.8%). **The real dose of label noise is therefore about 38% of the answers, not 61%.**
- The file `bird-plat-2.5k-v1.json`, labelled "pre-verification" in the repository, is in fact 99% identical
  to the corrected queries; it is not used.

**Two training sets** (`scripts/build_data.py`):

- **B (original):** the original BIRD question, hint and query.
- **C (corrected):** the experts' question, hint and query.

Whole triples are used, because 26% of the questions were reworded: an original question paired with a
corrected query (or the reverse) would be incoherent.

**Prompt:** the previous project's one-shot prompt, copied unchanged (`src/prompt.py`, from its commit
`27da0dd`): schema with types, keys and three example values per column, question, hint, and the answer
as JSON `{"sql": ...}`. Queries in the answers are joined onto one line with comments removed (a bug where
joining turned the rest of a query into a comment was found by running every query, and fixed; 5 questions).

**Length limit 8,192 tokens** (the context the previous project used). Only one database is longer:
`works_cycles` (its schema alone is about 15,000 tokens); its 112 questions are removed from both sets.

**Held-out questions.** BIRD-Platinum's own validation part (374 questions after removing works_cycles, 66
databases) is **not trained on**. It is used only to see what each model learned (section 5.4) and to watch
the training loss. Training uses the train part: **1,976 questions on 68 databases**, of which 739 (37.4%)
have a different result in B and C, and 34 original queries fail.

**Evaluation questions:** BIRD Mini-Dev, exactly as in the previous project: 6 development databases (266
questions) for every choice, 5 test databases (232, 231 scorable) run once. Both answer keys: the original,
and Arcwise-Plat-SQL (corrected). BIRD Train and Mini-Dev share no database.

## 3. Models

| Name | Model | Training | Role |
|---|---|---|---|
| A | Qwen3-4B, reasoning off | none | the small model before training |
| B1-B3 | Qwen3-4B + QLoRA | set B, seeds 1-3 | noisy labels |
| C1-C3 | Qwen3-4B + QLoRA | set C, seeds 1-3 | corrected labels |
| D (after the main results) | Qwen3-4B + QLoRA | all of BIRD Train except works_cycles and the held-out questions, original labels, seed 1 | more noisy data vs fewer clean data |
| 8B | Qwen3-8B, reasoning off | none | the previous project's model (existing results, not re-run) |
| OmniSQL | OmniSQL-7B (arXiv 2503.02240) | released | a heavily trained specialist |

**Three seeds per arm.** One training run per arm would confuse the effect of the labels with the luck of
one run. Three seeds per arm show how much results move between identical runs, and every B vs C comparison
is reported against that spread.

**Training settings, fixed now and not tuned** (`scripts/train_sft.py`): Unsloth QLoRA on
`unsloth/Qwen3-4B` loaded in 4 bits; LoRA rank 16, alpha 16, no dropout, on all attention and MLP
projections; learning rate 2e-4, cosine schedule, 5% warmup; batch 1 with 16-step gradient accumulation
(effective batch 16); 2 epochs (about 248 steps); 8-bit AdamW; bf16; loss on the answer only; the chat
template with reasoning off (the same empty `<think></think>` block the model sees at evaluation). These are
common QLoRA defaults. They are not tuned, because tuning on one arm would favour that arm, and tuning each
arm separately would make the comparison about tuning. The previous project's rule (choices on development
data only) is respected trivially: there are no choices. Seeds: 3407, 1, 2.

**Memory and time** (50-step test, longest examples first, `logs/smoke_8192.log`): peak GPU memory 5.1 GB of
8 GB on a 7,759-token example; about 680 tokens per second, so about 3 hours per training run. Seven runs
(B1-3, C1-3, plus D at about 4 times the data) is roughly 18 hours plus 12 hours.

**Serving.** Each adapter is merged into the base model, converted to GGUF at the same quantisation as the
previous project's Ollama models (Q4_K_M), and loaded in Ollama with Qwen3's chat template, under a name that
starts with `qwen3` so that the harness switches reasoning off as before. **Model A goes through the same
conversion with no adapter**, so A, B and C differ only by training. A check before anything else: A's
one-shot results on the development databases are compared with Ollama's official `qwen3:4b` build; a large
gap would mean the conversion or the template is wrong.

## 4. Evaluation (the previous project's harness, unchanged)

For every model, on the development databases, then once on the test databases:

- **one-shot query** (the trained format), on both answer keys;
- **five further attempts** at temperature 0.7 and the **model's own verdict** on its answer, for the
  checker;
- **agent version 2**, a secondary measure: the models are trained only on one-shot answers, and the agent
  asks for a different format (tool calls), so this measures whether fine-tuning damages what the model was
  not trained on. Run for A, B1 and C1 only.

**Checker:** the previous project's 21 signals and logistic regression, refitted **for each model** on its
development answers, with the four thresholds chosen by leaving one development database out at a time,
committed, and then applied once to the test databases.

## 5. Analyses

1. **Question 1.** Correct, silent and visible errors on the test databases, both keys, for A, each seed of
   B and C, and the mean of each arm. Main comparison: C vs B, question by question, for each of the 9
   seed pairs and pooled; intervals by bootstrap that resamples **whole databases** as well as questions (the
   previous audit noted that questions of one database are not independent). The question is not only
   whether C is more accurate, but **where B's extra errors go**: silent or visible.
2. **Answer-key alignment.** The original Mini-Dev answers were written by the same kind of annotators as
   BIRD Train's. A model trained on original BIRD answers may learn their habits, mistakes included, and so
   score relatively better on the original key than on the corrected one. Measured as (accuracy on the
   original key) minus (accuracy on the corrected key), for A, B and C.
3. **Question 2.** For each model: AUROC of (a) agreement of the five attempts alone, (b) the model's own
   verdict alone, (c) the full checker; the share of silent errors that are **confidently wrong** (all five
   attempts agree and the model approves its answer); and, at the frozen thresholds, the share of questions
   answered and the error among answers given. Compared A vs B vs C.
4. **What the model learned (held-out BIRD-Platinum questions, 374).** Each model answers the corrected
   question; its result is compared with both the original and the corrected reference. On the 153 held-out
   questions where the two references differ, a model that **reproduces the original wrong answer** has
   learned the annotators' mistake, not just failed. This measures the mechanism directly, on the training
   databases; it is not a test result.
5. **Question 3.** C (mean of seeds and each seed) vs the 8B's existing one-shot results, test databases,
   both keys.
6. **Reference points.** OmniSQL-7B with the same prompt (it was trained on another prompt format, so this
   is a lower bound for it; disclosed). D vs B vs C after the main results.
7. **Training curves** of every run (loss on training and held-out questions), reported, not used for any
   choice.

## 6. Order of work, and what is decided before what

1. **This plan**, committed.
2. **Conversion check and model A on the development databases** (one-shot, five attempts, verdict). Not on
   the test databases.
3. **Predictions** (`docs/predictions.md`), written knowing only A's development results and the previous
   project's results, committed **before any fine-tuned model is evaluated**.
4. Training B1-B3, C1-C3.
5. Development evaluations of all models; checkers fitted and thresholds chosen; committed.
6. Test databases, once per model and setup.
7. D, as a separate step with its own short plan and predictions.
8. Report, walkthrough, audit before anything is published.

Any change to this plan after step 3 is recorded in `docs/runs.md` with its date and the results known at
that point.

## 7. Limits known now

- One model family (Qwen3), one benchmark family (BIRD), one fine-tuning method (QLoRA), three seeds.
- About 2,000 training questions: far fewer than published text-to-SQL fine-tunes (SLM-SQL, OmniSQL). The
  question is the effect of label noise at this scale, not the best model possible on a laptop.
- B and C differ in about 38% of their answers, plus some wording. The result measures this dose of noise,
  not noise in general.
- The corrected labels are not perfect either; the experts' work is taken as the better reference.
- The evaluation keys are themselves imperfect; that is why both are reported (and why section 5.2 exists).
- Qwen3 may have seen BIRD questions during pre-training; this affects A, B and C equally.

## 8. Data and licences

BIRD is CC BY-SA 4.0. The ReViSQL repository has no licence file: BIRD-Platinum is used for training only,
is not redistributed (it is in `.gitignore`), and is cited. Trained weights are not published unless this
is clarified. The previous project's results are not copied, only read.
