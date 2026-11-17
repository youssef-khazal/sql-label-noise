# Evaluation harness (copied, not modified)

`src/` and `scripts/` are an exact copy of the previous project, sql-agent-reliability, at commit
`5740794113d30e98d8e0af6550ad0f90d485a000` (16 November 2026), so that the fine-tuned models are measured
by the same code, prompts, scoring, split and abstention method. Nothing in these two folders is edited;
any change needed is made in a separate file outside `harness/` and recorded in `docs/runs.md`.

The harness finds its data and writes its results relative to this folder:
- `harness/data/raw/minidev/MINIDEV` (BIRD Mini-Dev, CC BY-SA 4.0) and
  `harness/data/raw/arcwise/arcwise_plat_sql_only_with_diff.json` (Arcwise-Plat-SQL, CC BY-SA 4.0):
  copied from the previous project's `data/raw/` (sources in its `docs/data_sources.md`); not in git.
- `harness/results/`: one JSON line per question per run, as in the previous project.

Models are chosen with `SQLAGENT_MODEL=<ollama name>` and result files kept apart with `SQLAGENT_TAG`.
