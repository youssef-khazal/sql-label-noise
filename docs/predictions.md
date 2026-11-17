# Predictions, registered before any fine-tuned model is evaluated

Written 17 November 2026, evening, and committed before the first development-database answer of B1-B3 or C1-C3 exists. Judged later, as held
or failed, by the rule stated with each one; nothing below is changed after the runs.

## What is known when writing

- Model A (untrained Qwen3-4B, converted like the others), one-shot, development databases, original
  key: correct 32.0%, silent errors 48.5%, visible errors 19.5% (85 / 129 / 52 of 266). Its five attempts,
  its own verdicts, its corrected-key results and its checker are **not** known yet.
- The previous project's Qwen3-8B, one-shot: development 38.3 / 45.5 / 16.2 (original key), 42.9 / 42.1 /
  15.0 (corrected); test 38.5 / 42.4 / 19.0 (original), 41.1 / 39.4 / 19.5 (corrected).
- Training logs, including the loss on the 374 held-out BIRD-Platinum questions: B models end at 0.15
  against the original answers and 0.37 against the corrected ones (and the second number rises during
  the second epoch); C models end at 0.19 and 0.18. The three seeds of each arm are within 0.01.
- A quick check of three development questions per model (A, C1, B1): the fine-tuned models write in
  BIRD's style (T1/T2 aliases, CAST(... AS REAL)).
- Nothing about any fine-tuned model's accuracy on Mini-Dev, development or test.

Throughout, "B" and "C" mean the mean over the three seeds unless a seed is named, "points" are
percentage points of the 266 development or 231 scorable test questions, and the **test databases** decide.

## Question 1: noisy vs corrected labels

**P1. Fine-tuning removes most visible errors.** On the test databases (original key), visible errors are
at most 8% for every one of the six fine-tuned models, against A's (expected around 20%). Held if all six
are at or below 8%.

**P2. Fine-tuning helps both arms.** Test accuracy, corrected key: C at least 8 points above A, B at least
4 points above A. Held if both.

**P3. Corrected labels help, modestly.** Test accuracy, corrected key: C minus B between +1 and +7 points.
Held if inside the interval. (ReViSQL's 11-16% comes from reinforcement learning on a 235B model; plain
fine-tuning on ~2,000 examples, of which 37% have different results, should give much less.)

**P4. Most of the visible errors that fine-tuning removes become silent errors, not correct answers.**
Test, corrected key, for each arm: (A's silent errors) minus (the arm's silent errors) is smaller than
(A's visible errors) minus (the arm's visible errors), i.e. silent errors fall by less than visible errors
do. Held for an arm if this is true of its mean.

**P5. Noisy labels add silent errors.** Test, corrected key: B's silent-error rate above C's by at least
2 points. Held if so.

**P6. Answer-key alignment.** A model trained on original BIRD answers learns the annotators' habits, so
it scores relatively better on the original Mini-Dev key. Gap = (accuracy on original key) minus (accuracy on
corrected key), test databases. Held if B's gap exceeds C's gap by at least 2 points.

## Question 2: warning signals after fine-tuning

**P7. Fine-tuned models are more consistent.** Share of one-shot answers whose five attempts all give its
result: at least 15 points higher for B and for C than for A (development databases, original key). Held if
both.

**P8. The checker gets weaker.** AUROC of the frozen checker on the test databases (original key): below
A's for both B and C (mean of seeds). Held if both are below A's.

**P9. Confidently wrong.** Share of silent errors where all five attempts agree with the answer and the
model's own verdict approves it (test, corrected key): higher for B than for A, and higher for B than for C.
Held if both.

**P10. The model's own verdict becomes less useful.** AUROC of the verdict alone (correct vs wrong among
answers that ran, test, original key): lower for B and C than for A. Held if both.

## The mechanism (held-out BIRD-Platinum questions)

**P11. B learns the annotators' mistakes.** On the 153 held-out questions whose original and corrected
reference results differ, B's answer (corrected question) matches the original reference at least 1.5 times
as often as the corrected reference; C's matches the corrected reference more often than the original one.
Held if both.

## Question 3: small trained vs bigger untrained

**P12. A trained 4B reaches the untrained 8B.** Test, corrected key: C's accuracy at least that of the 8B's
one-shot (41.1%) minus 2 points, i.e. at least 39.1%. Held if so.

**P13. But not with fewer silent errors.** Test, corrected key: C's silent-error rate at least the 8B's
(39.4%) minus 2 points. Held if so (that is, the 4B does not clearly reduce silent errors even when it
matches the 8B's accuracy, because it trades visible errors for silent ones).

## Variation between runs

**P14.** The three seeds of an arm differ by at most 4 points in test accuracy (corrected key). Held if
true for both arms.

## Not predicted

D (more noisy data), OmniSQL-7B and the agent runs: their own short plan and predictions come later.
