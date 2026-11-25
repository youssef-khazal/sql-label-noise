# Data used in this repository, and its licence

The code of this repository is under the MIT licence (`LICENSE`). Some files also contain material from
datasets released under the **Creative Commons Attribution-ShareAlike 4.0** licence
(https://creativecommons.org/licenses/by-sa/4.0/).

## Sources

- **BIRD** training set and **BIRD Mini-Dev** (SQLite release of 2024): Jinyang Li et al., BIRD benchmark,
  https://bird-bench.github.io and https://github.com/bird-bench/mini_dev. CC BY-SA 4.0.
- **Arcwise-Plat-SQL**: Jin et al., "Pervasive Annotation Errors Break Text-to-SQL Benchmarks and
  Leaderboards", PVLDB 19(5), 2026 (arXiv 2601.08778). CC BY-SA 4.0 (source details in
  `harness/SOURCE.md` and the previous project's `docs/data_sources.md`).
- **BIRD-Platinum**: Zhu, Jin, Choi, Kang, "ReViSQL" (arXiv 2603.20004), files `bird-verified-train.json` and
  `bird-verified-val.json` of https://github.com/uiuc-kang-lab/ReViSQL at commit
  `9fac371aa22019e9912dcbd6572e8fe8194d352a`. The repository has no licence file; the questions derive from
  BIRD (CC BY-SA 4.0). Used here for training and evaluation only; **not redistributed**.

None of these datasets is included in this repository (`.gitignore`); download them as described in
`README.md`.

## Files of this repository that contain material derived from them

| File | What it contains |
|---|---|
| `harness/results/*.jsonl`, `harness/results/*.json` | Question ids, database names, the models' generated queries and verdicts, scores (no benchmark text, apart from values copied by the models) |
| `data/labels_check.jsonl` | BIRD-Platinum question ids, which fields the experts changed, whether each query runs, row counts and result fingerprints (no question or query text) |
| `REPORT.md`, `docs/*.md` | A few column names and error messages quoted to discuss them |

These files are shared under **CC BY-SA 4.0**, with credit to the authors above. The rest of the repository
(code, report, the project's own results) is the project's own work; the code is MIT-licensed. Trained
weights are not published.
