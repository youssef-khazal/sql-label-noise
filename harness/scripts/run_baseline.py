"""Step 1: the one-shot baseline. The model sees the schema and the question and writes one query.

    python scripts/run_baseline.py            # development databases (266 questions), needs Ollama + qwen3:8b
    python scripts/run_baseline.py --split test
    python scripts/run_baseline.py --scores   # scores only, from the saved answers

No tools, no retry: this is the number every later version of the agent has to beat, and the first
measurement of the silent-error rate (queries that run and return the wrong result).
Writes results/baseline_<split>.jsonl (resumable) and results/baseline_<split>_scores.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, execute, questions, schema_text  # noqa: E402
from sqlagent.llm import MODEL, TAG, THINK  # noqa: E402
from sqlagent.oneshot import ask  # noqa: E402
from sqlagent.scoring import outcome  # noqa: E402

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--scores", action="store_true")
    a = ap.parse_args()
    qs = questions(a.split)
    path = ROOT / "results" / f"baseline{TAG}_{a.split}.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["question_id"]] = r
    if not a.scores:
        schemas, t0 = {}, time.time()
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(qs):
                if q["question_id"] in done:
                    continue
                if q["db_id"] not in schemas:
                    schemas[q["db_id"]] = schema_text(q["db_id"])
                t1 = time.time()
                sql = ask(q, schemas[q["db_id"]])
                gold = execute(q["db_id"], q["SQL"], timeout=300)
                pred = execute(q["db_id"], sql) if sql else {"ok": False, "error": "no query returned"}
                r = {"question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"],
                     "sql": sql, "outcome": outcome(pred, gold), "error": pred.get("error"),
                     "rows": len(pred["rows"]) if pred["ok"] else None, "seconds": round(time.time() - t1, 1)}
                done[q["question_id"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{i + 1}/{len(qs)}] {q['db_id']} {r['outcome']} {time.time() - t0:.0f} s")
    rs = [done[q["question_id"]] for q in qs if q["question_id"] in done]
    c = Counter(r["outcome"] for r in rs)
    by = defaultdict(Counter)
    for r in rs:
        by[r["difficulty"]][r["outcome"]] += 1
    unscorable = sum(r["outcome"] == "unscorable" for r in rs)
    rs = [r for r in rs if r["outcome"] != "unscorable"]
    n = max(len(rs), 1)
    res = {"model": MODEL, "reasoning": THINK, "split": a.split, "questions": len(qs), "answered": len(rs), "unscorable": unscorable,
           "correct": round(c["correct"] / n, 4),
           "silent_errors": round(c["wrong"] / n, 4),     # ran, wrong result: nothing warns the user
           "visible_errors": round(c["error"] / n, 4),    # the query failed: the user sees it
           "by_difficulty": {d: {k: round(v / sum(cc.values()), 4) for k, v in cc.items()} for d, cc in by.items()},
           "median_seconds": sorted(r["seconds"] for r in rs)[len(rs) // 2] if rs else None}
    if TAG:
        base = {r["question_id"]: r for r in map(json.loads, (ROOT / "results" / f"baseline_{a.split}.jsonl").read_text(encoding="utf-8").splitlines())}
        both = [(base[r["question_id"]]["outcome"], r["outcome"]) for r in rs if r["question_id"] in base]
        res["vs_main_baseline"] = {"main_correct": round(sum(b == "correct" for b, _ in both) / len(both), 4),
                                   "fixed": sum(b != "correct" and g == "correct" for b, g in both),
                                   "broken": sum(b == "correct" and g != "correct" for b, g in both)}
    (ROOT / "results" / f"baseline{TAG}_{a.split}_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
