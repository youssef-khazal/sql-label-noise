# Extension: more noisy data (D), a heavily trained specialist (OmniSQL-7B), the agent

Written 19 November 2026, after the main test results (`results/summary_test.json`, `results/stats.json`,
`docs/predictions_results.md`) and the held-out check (`logs/heldout.log`) were known; committed before any
of the runs below. These three steps were listed in the plan (sections 3, 4, 5.6) as coming after the
main results, with their own predictions.

## D: all of BIRD Train, original labels

- Data: `scripts/build_full.py`: BIRD's train.json minus works_cycles and minus the 398 BIRD-Platinum
  held-out questions: 8,580 questions (4.3 times B's 1,976; B's questions are a subset of D's, with the same
  original labels).
- Training: exactly the settings of B and C (2 epochs, seed 3407, one run, D1), with checkpoints every 50
  steps so that interruptions resume (`--save-steps 50`; this changes nothing in what is learned).
  About 13 hours.
- Evaluation: as for B and C (development, then test once; checker fitted on development and frozen;
  held-out check).
- Question: does four times more noisy data beat less, corrected data?

## OmniSQL-7B

- Converted like the others (`scripts/omnisql_to_ollama.py`: 16-bit weights, llama.cpp Q4_K_M, the
  chat template of qwen2.5-coder:7b), evaluated with the same harness and prompt. It was trained on
  SynSQL-2.5M (synthetic) plus Spider and BIRD training data, to reason and then give SQL in a code block;
  the harness asks for JSON with no reasoning, so its scores are a **lower bound** for it.

## Agent version 2 for A, B1, C1

- The previous project's agent (tools: value look-up, trial query; up to 6 steps), development and test,
  both keys. Measures whether fine-tuning on one-shot answers damages a format it was not trained on.
  No checker for the agent.

## Predictions (test databases, judged by the stated rule)

**PD1.** Corrected key: D's accuracy at least 3 points above B's mean (46.6%).
**PD2.** Corrected key: D's silent errors at least 2 points above C's mean (27.1%).
**PD3.** Key alignment (original-key minus corrected-key accuracy): D's gap at least B's (+1.2).
**PD4.** Held-out questions where the references differ (153): D matches the original reference more often
than B's mean (31.3).
**PD5.** Original key: D's visible errors at most B's mean (21.9%).

**PO1.** Corrected key: OmniSQL's accuracy below C's mean (46.8%) in this harness.
**PO2.** OmniSQL's key alignment gap at least +2 points (it was trained on BIRD's original labels too).

**PA1.** Corrected key: the agent's gain over the one-shot answer is at least +3 points for A, and smaller for
B1 and for C1 than for A.
**PA2.** Test, original key: visible errors plus no-answer of the agent higher for B1 and for C1 than for A.

## Order

1. Commit this file.
2. Build D, train D1 (GPU); meanwhile download and convert OmniSQL (processor).
3. Convert D1; evaluate D1 and OmniSQL on development, then test; D1 held-out check; agent runs.
4. Judge PD1-PA2 in `docs/predictions_results.md`.
