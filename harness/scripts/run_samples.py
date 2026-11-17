"""Step 3, data collection: several independent one-shot attempts per question.

    python scripts/run_samples.py            # 5 attempts per question, development databases
    python scripts/run_samples.py --split test

Each attempt uses temperature 0.7 and its own seed. For each one we keep the query, whether it is right,
and a fingerprint of its result. When the attempts agree, is the answer more often right? That is the
simplest confidence signal, and the reference point for the others.
Writes results/samples<tag>_<split>.jsonl (resumable; the tag comes from SQLAGENT_TAG, empty by default).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, execute, questions, schema_text  # noqa: E402
from sqlagent.llm import TAG  # noqa: E402
from sqlagent.oneshot import ask  # noqa: E402
from sqlagent.scoring import outcome, signature  # noqa: E402

N, TEMPERATURE = 5, 0.7


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    a = ap.parse_args()
    qs = questions(a.split)
    path = ROOT / "results" / f"samples{TAG}_{a.split}.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = set()
    if path.exists():
        done = {json.loads(line)["question_id"] for line in path.read_text(encoding="utf-8").splitlines()}
    schemas, t0 = {}, time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i, q in enumerate(qs):
            if q["question_id"] in done:
                continue
            if q["db_id"] not in schemas:
                schemas[q["db_id"]] = schema_text(q["db_id"])
            gold = execute(q["db_id"], q["SQL"], timeout=300)
            attempts = []
            for k in range(N):
                sql = ask(q, schemas[q["db_id"]], temperature=TEMPERATURE, seed=k + 1)
                pred = execute(q["db_id"], sql) if sql else {"ok": False, "error": "no query returned"}
                attempts.append({"sql": sql, "outcome": outcome(pred, gold), "signature": signature(pred)})
            f.write(json.dumps({"question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"],
                                "attempts": attempts}) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(qs)}] {q['db_id']} {[x['outcome'] for x in attempts]} {time.time() - t0:.0f} s")
    print("done")


if __name__ == "__main__":
    main()
