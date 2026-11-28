# Runs, and changes to the plan

Every training and evaluation run, with its variables and files, and every departure from
`docs/plan.md`, dated, with what was known at that point.

## Training (scripts/train_all.py, settings of plan section 3)

| Run | Data | Seed | Started | Hours | Log |
|---|---|---|---|---|---|
| smoke_8192 | C, longest first, 50 steps, accumulation 4 | 3407 | 16 Nov 22:49 | 0.4 | memory test only, not a model of the study |
| C1 | train_C_corrected (train part) | 3407 | 16 Nov 23:28 | 3.03 | logs/C1.log |
| B1 | train_B_original (train part) | 3407 | 17 Nov 02:29 | 3.02 | logs/B1.log |
| C2 | train_C_corrected | 1 | 17 Nov 05:30 | 3.03 | logs/C2.log |
| B2, C3, B3 | | 1, 2, 2 | 17 Nov from 08:32 | | |

## Conversion to Ollama (scripts/to_ollama.py)

Adapter merged into the 16-bit Qwen/Qwen3-4B on the processor, GGUF Q4_K_M with llama.cpp b12466
(`scripts/setup_llamacpp.py`), Modelfile = qwen3:8b's template and parameters
(`configs/qwen3_8b.modelfile`), Ollama names `qwen3-4b-<run>`. Model A: same path, no adapter.

## Evaluation (scripts/evaluate.py, harness unchanged)

Per model, `SQLAGENT_MODEL=qwen3-4b-<run> SQLAGENT_TAG=_<run>`, then the same with `SQLAGENT_DATA=fixed`:
run_baseline, run_samples, run_judge --source baseline_<run>[_fix], extract_features --sources
baseline_<run>[_fix], fit_abstention --source baseline_<run>[_fix] (--apply on test). Files in
harness/results/.

## Changes and precisions (dated)

- **17 Nov, before any evaluation.** Held-out loss is computed before training and after each epoch
  (plan section 5.7); known before the predictions are written (B: loss vs original answers falls to
  0.15, vs corrected rises to 0.38 in epoch 2; C: 0.19-0.20 vs both). The predictions say so.
- **17 Nov.** Ollama's importer no longer offers Q4_K_M from safetensors (only int4, int8, nvfp4, mxfp4,
  mxfp8), so the GGUF files are made with llama.cpp, as the plan's first version said ("convert to GGUF").
- **17 Nov.** The checker of a one-shot answer in the previous project also used agreement with the
  agent's answer (`other_agrees`). The fine-tuned models are not all run as agents (plan section 4), so this
  feature is constant (zero) for them and drops out. For the comparison with the 8B (question 3), the 8B's
  one-shot checker is refitted the same way from its stored results (processor only).
- **17 Nov.** The corrected key is handled exactly as in the previous project: the harness's
  prepare_fixed.py (code unchanged, its lists of runs set by evaluate.py) keeps the stored answer of every
  question whose text did not change; only reworded questions are answered again.
- **17 Nov, evening.** Ollama's `qwen3:4b` is now the July 2025 "thinking" model (context 262,144,
  reasoning cannot be turned off: 64 of 266 answers without a query), not the Qwen3-4B used here, so the
  planned conversion check against it is void (`harness/results/baseline_official4b_dev.jsonl`, kept,
  not used). Replaced by `scripts/hf_check.py`: the same development questions answered by the model as
  trained (Unsloth 4-bit base plus adapter, no merge, no GGUF), compared with the Ollama model, for A and C1.
- **17 Nov, evening.** The harness's one-shot script compares any tagged run with the 8B's file
  `results/baseline_<split>.jsonl`; the 8B's stored files of the previous project (one-shot answers on both
  keys, attempts, verdicts, features) were copied into `harness/results/` under their original names. They
  are the 8B reference of question 3. No harness code changed.
- **17 Nov, evening.** Predictions written (`docs/predictions.md`) knowing A's one-shot development
  results only (not its attempts, verdicts or checker).
- **18 Nov, 00:30.** Conversion check, model A (`logs/hf_check.log`): training-time model 83 correct /
  118 silent / 65 visible of 266, Ollama model 85 / 129 / 52; same outcome on 180 questions, identical
  query on 55. Accuracy matches; the difference in visible errors is mostly replies that are not valid
  JSON without Ollama's JSON mode. Conversion judged sound. The C1 check crashed (the first model's GPU
  memory was not released in the same process); it now runs one process per model.
- **18 Nov, 00:30.** The harness's prepare_fixed.py carries verdicts over through a fixed dictionary of the
  previous project's run names, so it failed for the new names after carrying answers and attempts over.
  `evaluate.py` now applies the same rule for the verdicts itself (prepare_fixed.py unchanged).
- **18 Nov, 15:10. Development databases finished for all seven models** (`results/summary_dev.json`,
  `scripts/summary.py dev`). The checkers (`harness/results/abstention_baseline_<run>[_fix]_<run>[_fix].json`)
  and their thresholds are committed here, before any test run, and are applied unchanged. Seen on the
  development databases, before the test run, and stated so that the test results can be read against it:
  visible errors do not fall with fine-tuning (A 19.5%, B 19.2%, C 23.1%, original key), because the
  fine-tuned models write BIRD's T1/T2 aliases and often attach a column to the wrong alias ("no such column
  T2.x"); the share of answers whose five attempts all agree falls from 70% (A) to about 34%; the checker's
  AUROC rises (A 0.68, B 0.76, C 0.71); on the corrected key C is 5.4 points above B. Several predictions
  (P1, P7, P8, P9) point the other way on these databases. Nothing in the plan, the predictions, the
  models or the checkers is changed because of this.
- **18 Nov.** `scripts/run_heldout.py` written for plan section 5.4 (held-out BIRD-Platinum questions).
- **19 Nov.** Main results judged (`docs/predictions_results.md`); statistics in `results/stats.json`.
  Extension planned with its own predictions (`docs/extension_plan.md`), committed before its runs.
  `train_sft.py` gains `--save-steps` (checkpoints and resume, for the 13-hour D run); its log is now
  appended to, so a resumed run keeps its history.
- **19-22 Nov.** D1 trained (`logs/D1.log`): 8,580 examples, 1,074 steps, 12.4 h of training, peak GPU
  5.2 GB; held-out loss at the end 0.113 against original answers, 0.393 against corrected ones (B: 0.149 and
  0.37). OmniSQL-7B downloaded, converted (llama.cpp b12466, Q4_K_M) and created in Ollama as `omnisql-7b`.
- **22 Nov.** Evaluation order for the extension, run unattended in one block: D1 and OmniSQL on the
  development databases (checkers fitted there), then on the test databases (`fit_abstention --apply` reads the
  development checker unchanged), then the held-out check of D1, then the agent runs. The order is visible in
  `logs/evaluate_dev.log`, `logs/evaluate_test.log` and the file times; the results are committed together.
- **23 Nov, 23:00. D2 and D3 added (seeds 1 and 2), decided after D1's test results were known.** Reason: D1
  is one run, B's seeds differ by up to 4 points, and D's silent-error difference with C is borderline
  (+5.8, CI 0.1 to 11.3). Planning three seeds for D from the start would have been better. PD1-PD5 stay
  judged on D1 as registered; D2 and D3 are reported as a check of how much of D1's result is run-to-run
  variation, not as new tests of those predictions.
- **25 Nov.** D2 and D3 trained (D3 interrupted at step 650 for about 3 hours and resumed from its
  checkpoint; its logged "loss 0.0367" is the Trainer's average over the resumed session divided by all
  steps, not comparable with the other runs' averages), converted, evaluated (development, test) and
  held-out checked. Test, corrected key, D1/D2/D3: correct 54.1/52.8/51.1, silent 32.9/33.3/32.9,
  visible 13.0/13.9/16.0. D minus C, silent errors, three runs each: +5.9 points (CI over questions 1.2 to
  10.7, over databases 1.4 to 9.6, all 9 run pairs positive). Held-out, references differ (153): D matches the
  original reference 39/38/40 times, the corrected one 57/61/53.
- **25 Nov.** Git history rewritten before publication to remove assistant co-author lines from commit
  messages (contents and dates of every commit unchanged; 24 commits). Commit references updated: plan
  `0598bfb`, predictions `bbc33e8`, development results and frozen checkers `eccd594`, extension plan
  `7c65d93`.
- **25 Nov.** Audit (`docs/audit_2026-11.md`). Fixes in progress. `stats.py`: databases with an exact tie
  were counted as agreeing (C minus B silent: test 3 of 5 lower, 1 tied, not 4 of 5; development and test 9 of 11,
  1 tied, not 10 of 11); fixed. New `scripts/stats_runs.py` (run-level bootstrap, database t-intervals, same-text
  vs reworded). Extension 2 planned (`docs/extension2_plan.md`, G1-G4) before its runs.
- **25-28 Nov.** Extension 2 (`docs/extension2_plan.md`): G1 and G2 checks; E1-E3, B4-B6, C4-C6 trained
  (about 3.1 h each), converted, evaluated on development and test databases, held-out checked; no failure.
  Judged in `docs/predictions_results.md`: 5 held, 2 failed.
