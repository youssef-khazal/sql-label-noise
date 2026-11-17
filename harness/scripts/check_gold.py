"""Step 0: check the benchmark and the harness. Runs the 498 reference queries, each twice.

    python scripts/check_gold.py [db_id ...]

Every reference query must run, and must equal itself under the scoring rule (a query whose result
changes between two runs cannot be scored). Writes results/gold_check.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import DEV_DBS, ROOT, TEST_DBS, execute, questions  # noqa: E402
from sqlagent.scoring import same_result, same_result_strict  # noqa: E402


def main() -> None:
    only = set(sys.argv[1:])
    path = ROOT / "results" / "gold_check.json"
    path.parent.mkdir(exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {}
    for q in questions():
        key = str(q["question_id"])
        if key in done or (only and q["db_id"] not in only):
            continue
        t0 = time.time()
        a = execute(q["db_id"], q["SQL"])
        dt = time.time() - t0
        b = execute(q["db_id"], q["SQL"]) if a["ok"] else a
        done[key] = {"db_id": q["db_id"], "difficulty": q["difficulty"], "ok": a["ok"],
                     "error": a.get("error"), "rows": len(a["rows"]) if a["ok"] else None,
                     "empty": a["ok"] and len(a["rows"]) == 0, "seconds": round(dt, 2),
                     "stable": a["ok"] and b["ok"] and same_result(a["rows"], b["rows"]),
                     "set_equals_multiset": a["ok"] and same_result_strict(a["rows"], list(set(a["rows"])))}
        path.write_text(json.dumps(done, indent=1), encoding="utf-8")
    v = list(done.values())
    print(json.dumps({"checked": len(v), "ran": sum(x["ok"] for x in v), "stable": sum(x["stable"] for x in v),
                      "empty_results": sum(x["empty"] for x in v),
                      "with_duplicate_rows": sum(x["ok"] and not x["set_equals_multiset"] for x in v),
                      "slowest_seconds": max((x["seconds"] for x in v), default=0),
                      "dev_questions": sum(x["db_id"] in DEV_DBS for x in v),
                      "test_questions": sum(x["db_id"] in TEST_DBS for x in v),
                      "by_difficulty": dict(Counter(x["difficulty"] for x in v))}, indent=1))


if __name__ == "__main__":
    main()
