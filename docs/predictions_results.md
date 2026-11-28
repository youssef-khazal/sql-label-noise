# Predictions: results

Judged 19 November 2026 against `docs/predictions.md` (registered at commit `02a5c85`, before any
fine-tuned model was evaluated), with the rule written in each prediction. Numbers: test databases,
`results/summary_test.json`, `results/stats.json`, `logs/heldout.log`. "B", "C" = mean of three seeds.
**Held 5, failed 8, mixed 1.**

| | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | Visible errors at most 8% for all six fine-tuned models (original key) | 19.0 to 29.0% | **Failed** |
| P2 | Corrected key: C at least 8 points above A, B at least 4 | C +11.3, B +11.1 (A 35.5%) | **Held** |
| P3 | Corrected key: C minus B between +1 and +7 points | +0.1 (95% CI -4.3 to +4.5) | **Failed** |
| P4 | Silent errors fall by less than visible errors (corrected key), per arm | B: silent -3.6, visible -7.5 (held); C: silent -8.4, visible -2.9 (failed) | **Mixed** |
| P5 | Corrected key: B's silent errors at least 2 points above C's | +4.8 (CI over questions 0.3 to 9.2; all 9 seed pairs same sign; with development databases +6.2, CI 3.0 to 9.5) | **Held** |
| P6 | Key alignment: B's (original minus corrected accuracy) exceeds C's by at least 2 points | 3.9 (CI 0.3 to 7.6; whole databases 1.9 to 6.0) | **Held** |
| P7 | All-five-agree share at least 15 points higher for B and C than A (development, original key) | A 70.1%, B 35.1%, C 33.1%: lower, not higher | **Failed** |
| P8 | Frozen checker AUROC (test, original key) below A's for B and C | A 0.813, B 0.816, C 0.833 | **Failed** |
| P9 | Confidently wrong share of silent errors (test, corrected key): B above A and above C | A 24.4%, B 4.0%, C 4.4% | **Failed** |
| P10 | Verdict-alone AUROC (test, original key) lower for B and C than A | A 0.701, B 0.692, C 0.730 | **Failed** (B lower, C higher) |
| P11 | Held-out, references differ (153): B matches original at least 1.5 times as often as corrected; C matches corrected more often | B: original 31.3, corrected 49.7 (ratio 0.63); C: 26.0 vs 73.3; A: 19 vs 43 | **Failed** (C part held) |
| P12 | Corrected key: C at least 39.1% | 46.8% | **Held** |
| P13 | Corrected key: C's silent errors at least 37.4% (the 8B's 39.4% minus 2) | 27.1% (8B 39.4%; difference -12.3, all 5 databases) | **Failed** |
| P14 | Seeds of an arm within 4 points of test accuracy (corrected key) | B 44.2-48.1 (3.9), C 45.9-47.6 (1.7) | **Held** |

## What the failures say

- **P1, P4 (C), P7, P8, P9, P10, P13 failed in the same direction:** the expected price of fine-tuning (fewer
  visible errors bought with more silent, more confident ones) did not appear. Visible errors stay high
  because the fine-tuned models adopt BIRD's T1/T2 aliases and misattribute columns; the models become
  *less* self-consistent, and the warning signals work as well or better. The pessimistic picture behind
  these predictions was wrong.
- **P3:** corrected labels did not change accuracy on the test databases (+0.1); they changed *how* the
  model fails (P5): 4.8 fewer silent errors and 4.6 more visible ones. On development and test together C
  is 3.0 points more accurate (CI -0.2 to 6.2): a small gain at most.
- **P11:** the pull of the original labels is real (B reproduces the annotators' answer more often than C or
  A, and finds the corrected answer less often) but smaller than predicted. The models were given the
  corrected wording of each question, which favours the corrected answer for every model.

## Extension (registered in `docs/extension_plan.md`, commit `a91c49a`, before its runs)

Judged 23 November 2026. Test databases; D and OmniSQL are one run each. **Held 5, failed 4.**

| | Prediction | Result | Verdict |
|---|---|---|---|
| PD1 | Corrected key: D at least 3 points above B (46.6%) | D 54.1% (+7.5; CI 2.6 to 12.6) | **Held** |
| PD2 | Corrected key: D's silent errors at least 2 points above C's (27.1%) | D 32.9% (+5.8; CI 0.1 to 11.3) | **Held** |
| PD3 | Key alignment gap: D's at least B's (+1.2) | D -1.3 (52.8% original key, 54.1% corrected) | **Failed** |
| PD4 | Held-out, references differ: D matches the original reference more often than B (31.3) | D 39 (corrected 57) | **Held** |
| PD5 | Original key: D's visible errors at most B's (21.9%) | D 12.6% | **Held** |
| PO1 | Corrected key: OmniSQL below C (46.8%) | OmniSQL 55.8% | **Failed** |
| PO2 | OmniSQL's key alignment gap at least +2 | -4.7 (51.1% original, 55.8% corrected) | **Failed** |
| PA1 | Corrected key: agent gain at least +3 for A, smaller for B1 and C1 | A +11.3 (35.5 to 46.8), C1 +8.2 (47.6 to 55.8), B1 -1.7 (48.1 to 46.3) | **Held** |
| PA2 | Original key: agent visible errors plus no answer higher for B1 and C1 than A (16.9%) | C1 17.3%, B1 16.0% | **Failed** |

What the extension adds:
- **More noisy data (D) buys accuracy, not fewer silent errors.** D is the most accurate of the fine-tuned
  models (54.1% corrected key) because its visible errors fall to 13%, but its silent errors (32.9%) are
  above C's (27.1%) and B's (31.9%), and it is confident again: its verdict approves 85% of its answers and
  22% of its silent errors are "confidently wrong" (A 24%, B and C about 4%). D also reproduces the original
  annotators' answer on held-out questions most often of all models (39 of 153).
- **OmniSQL-7B**, trained on 2.5 million examples, has the same profile: 55.8% correct, 10.8% visible,
  33.3% silent, 30% of silent errors confidently wrong.
- **C1 with the agent** is the best combination measured: 55.8% correct and 25.5% silent errors (corrected
  key), the highest accuracy tied with OmniSQL and the fewest silent errors of any setup. B1 gains nothing
  from the agent (-1.7 points).

## Extension 2 (registered in `docs/extension2_plan.md`, commit `eb439d2`, before its runs)

Judged 28 November 2026 (`results/stats_runs.json`, `results/summary_*.json`, `logs/hf_check.log`,
`logs/no_think_check.log`). Six runs of B and C, three of E. **Held 5, failed 2.**

| | Prediction | Result | Verdict |
|---|---|---|---|
| PX1 | Ollama vs training-time accuracy within 4 points, silent within 6 (B1, C2) | B1: 103 vs 105 correct, 114 vs 118 silent; C2: 110 vs 114, 99 vs 106 (of 266) | **Held** |
| PX2 | Without " /no_think", one-shot test accuracy of B1 and C1 changes by at most 3 points | B1 -1.7 (115 to 111 of 231); C1 0.0 | **Held** |
| PX3 | E's silent errors at least 3 points below B's (dev + test, corrected key) | -2.7 (runs and questions CI -6.8 to +1.3) | **Failed** |
| PX4 | E's silent errors within 2 points of C's | E minus C +2.3 (C minus E -2.3, CI -5.7 to +0.7) | **Failed** |
| PX5 | Six runs: C minus B silent errors at most -3, CI excluding 0 (dev + test) | -5.0 (CI -8.6 to -1.6; database t-interval -8.4 to -1.6; 10 of 11 databases lower; all 6 C runs below all 6 B runs, one-sided p = 1/924) | **Held** |
| PX6 | Six runs, test only: C minus B silent between -2 and -8 | -3.9 (CI -8.6 to +0.7) | **Held** |
| PX7 | Six runs, dev + test: C minus B accuracy within plus or minus 4 | +2.6 (CI -0.9 to +6.1) | **Held** |

What it adds: with six runs per arm the silent-error effect of corrected labels is robust on all 497 questions
and on the 372 whose wording is unchanged (-4.4, CI -8.2 to -0.6), and suggestive on the test databases alone.
E splits it roughly in half between the result-changing corrections (E minus B -2.7) and the style-only rewrites
(C minus E -2.3); neither half is clear on its own, so the effect cannot be attributed to correctness alone.
On BIRD's original key the silent-error difference disappears (-1.0, CI -4.6 to +2.4).
