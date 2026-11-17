"""Step 3, data collection: the model judges an answer that was already given.

    python scripts/run_judge.py --source baseline      # judge the one-shot answers (development databases)
    python scripts/run_judge.py --source agent         # judge the agent's answers

For each answer that ran, the model sees the question, the query and the first rows of its result, and
says whether the query answers the question, with a confidence from 0 to 100. Published work finds that
small models are weak judges of their own SQL; this measures it for this model.
Writes results/judge_<source><tag>_<split>.jsonl (resumable; the tag comes from SQLAGENT_TAG, empty by default).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.agent import _show  # noqa: E402
from sqlagent.db import ROOT, execute, questions, schema_text  # noqa: E402
from sqlagent.llm import TAG, chat, hint  # noqa: E402

PROMPT = """You check SQL written by someone else. Database:

{schema}

Question: {question}
Hint: {evidence}

Proposed SQLite query:
{sql}

Its result: {result}

Does this query correctly and completely answer the question? Look for: wrong table or column, wrong
filter value, missing or extra condition, wrong join (rows multiplied or lost), wrong aggregation,
columns that were not asked for.
Answer with JSON only: {{"correct": true or false, "confidence": <0 to 100, how sure you are of your verdict>, "problem": "<one short sentence, or empty>"}}"""


def judge(q: dict, sql: str, schema: str, call=chat) -> dict | None:
    res = execute(q["db_id"], sql, timeout=20)
    msg = [{"role": "user", "content": PROMPT.format(schema=schema, question=q["question"], evidence=hint(q),
                                                     sql=sql, result=_show(res))}]
    for attempt in range(2):
        try:
            j = json.loads(call(msg, num_ctx=8192))
            return {"says_correct": bool(j.get("correct")), "confidence": float(j.get("confidence", 50)),
                    "problem": str(j.get("problem", ""))[:200]}
        except Exception as e:
            print(f"  model call failed ({type(e).__name__}), attempt {attempt + 1}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="baseline")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    a = ap.parse_args()
    src = ROOT / "results" / f"{a.source}_{a.split}.jsonl"
    if not src.exists():
        sys.exit(f"{src.name} not found: run the {a.source} first")
    answers = {r["question_id"]: r for r in map(json.loads, src.read_text(encoding="utf-8").splitlines())}
    path = ROOT / "results" / f"judge_{a.source}{TAG}_{a.split}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["question_id"] for line in path.read_text(encoding="utf-8").splitlines()}
    schemas, t0 = {}, time.time()
    todo = [q for q in questions(a.split) if q["question_id"] in answers and q["question_id"] not in done
            and answers[q["question_id"]]["outcome"] in ("correct", "wrong")]
    with open(path, "a", encoding="utf-8") as f:
        for i, q in enumerate(todo):
            if q["db_id"] not in schemas:
                schemas[q["db_id"]] = schema_text(q["db_id"])
            r = answers[q["question_id"]]
            v = judge(q, r["sql"], schemas[q["db_id"]])
            if v is None:
                continue
            f.write(json.dumps({"question_id": q["question_id"], "db_id": q["db_id"], "outcome": r["outcome"], **v}) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(todo)}] {q['db_id']} answer is {r['outcome']}, judge says {'correct' if v['says_correct'] else 'wrong'} ({v['confidence']:.0f}) {time.time() - t0:.0f} s")
    print("done")


if __name__ == "__main__":
    main()
