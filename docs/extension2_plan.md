# Extension 2: the audit's checks (G1-G4), planned before the runs

Written 25 November 2026, after the audit (`docs/audit_2026-11.md`) and after every result so far was
known (main, extension, D2-D3). Committed before any of the runs below. The re-analysis the audit asked for
(run-level bootstrap, tie counting, same-text vs reworded split) is in `scripts/stats_runs.py` /
`results/stats_runs.json` and was computed before this plan: C minus B silent errors, corrected key, with run
variation included: test -4.8 (CI -10.4 to +0.9), development and test -6.2 (-10.5 to -1.8); on questions whose
wording is unchanged, development and test, -5.3 (-10.0 to -0.4); key gap B minus C 3.9 on test, of which +1.1 on
unchanged questions.

## G1. Conversion check for B (audit S3)
`scripts/hf_check.py B1 C2`: development questions answered by the model as trained and by the Ollama model.

## G2. The " /no_think" suffix (audit S2)
`scripts/no_think_check.py B1 C1`: Ollama variants whose template drops the " /no_think" line; test questions,
one-shot, original key, compared with the stored answers.

## G3. Control arm E (audit S1)
`scripts/build_control_e.py`: B's 1,976 questions, with the corrected triple only where the original and
corrected queries give different results (739), the original triple elsewhere (including the 353 style-only
rewrites). Measured: in training labels, T1/T2 aliases B 76.7%, E 57.6%, C 54.4%; CTEs 0.0%, 5.9%, 7.5%. So E does
not remove the style difference: most of it comes with the result-changing corrections. What E separates:
**E minus B** = the result-changing corrections (with the style they carry); **C minus E** = the style-only
rewrites (no change of result). Three runs (seeds 3407, 1, 2), same settings as B and C.

## G4. Three more runs of B and C (audit B2)
B4-B6 and C4-C6, seeds 3, 4, 5, same settings. Six runs per arm.

Everything is evaluated exactly as before: development databases (checker fitted there), then the test databases
once, both keys; held-out check. Order: G1, G2, training (E1-E3, B4, C4, B5, C5, B6, C6), conversion, development,
test, held-out. About 70 hours of GPU.

## Predictions (judged with `scripts/stats_runs.py`; "B", "C", "E" = mean over all their runs)

- **PX1 (G1).** For B1 and C2, Ollama vs training-time accuracy within 4 points; silent errors within 6 points.
- **PX2 (G2).** Without " /no_think", one-shot test accuracy (original key) of B1 and of C1 changes by at most
  3 points.
- **PX3 (G3).** Development and test, corrected key: E's silent errors at least 3 points below B's.
- **PX4 (G3).** Development and test, corrected key: E's silent errors within 2 points of C's (the style-only
  rewrites matter little for silent errors).
- **PX5 (G4).** Six runs per arm, development and test, corrected key: C minus B silent errors at most -3 points,
  with a run-and-question interval that excludes 0.
- **PX6 (G4).** Six runs per arm, test only, corrected key: C minus B silent errors between -2 and -8 points.
- **PX7 (G4).** Six runs per arm, development and test, corrected key: C minus B accuracy within plus or minus 4
  points.

The documents (REPORT, README, walkthrough, handover) are rewritten once these results are in, together with the
audit's other fixes; the headline becomes the development-and-test result with run variation included, and the
test-only result is reported as suggestive.
