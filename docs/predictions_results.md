# Predictions: results

Judged 19 November 2026 against `docs/predictions.md` (registered at commit `75627ee`, before any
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
