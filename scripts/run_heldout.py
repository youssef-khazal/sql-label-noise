"""The mechanism check (plan section 5.4): the 374 held-out BIRD-Platinum questions (never trained on;
works_cycles excluded), answered one-shot by each Ollama model with the corrected question and hint and the
same prompt as everywhere else. Each answer is compared with BOTH references: the original BIRD query and
the experts' corrected query (harness scoring: sets of rows, decimals rounded). On questions where the two
references give different results, does the model reproduce the original annotators' answer?

    python scripts/run_heldout.py A C1 B1 C2 B2 C3 B3
One process per model (the harness reads SQLAGENT_MODEL when it is imported). Resumable.
Writes harness/results/heldout_<run>.jsonl and logs/heldout.log.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(ROOT / "logs" / "heldout.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def execute(db_id: str, sql: str, timeout: float = 120.0) -> dict:
    """Same contract as the harness's db.execute, on a BIRD Train database."""
    import sqlite3
    sys.path.insert(0, str(ROOT / "src"))
    import prompt
    con = prompt.connect(db_id)
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 100_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(100_001)
        return {"ok": True, "rows": rows[:100_000]}
    except (sqlite3.Error, sqlite3.Warning) as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        timer.cancel()
        con.close()


def one(run: str) -> None:
    os.environ["SQLAGENT_MODEL"] = f"qwen3-4b-{run.lower()}"
    sys.path.insert(0, str(ROOT / "harness" / "src"))
    sys.path.insert(0, str(ROOT / "src"))
    import prompt
    from sqlagent.oneshot import ask
    from sqlagent.scoring import outcome

    qs = [r for r in json.load(open(ROOT / "data" / "raw" / "bird_platinum" / "bird-verified-val.json", encoding="utf-8"))
          if r["db_id"] != "works_cycles"]
    path = ROOT / "harness" / "results" / f"heldout_{run.lower()}.jsonl"
    done = {json.loads(l)["question_id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
    schemas: dict[str, str] = {}
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(qs):
            if r["question_id"] in done:
                continue
            db = r["db_id"]
            if db not in schemas:
                schemas[db] = prompt.schema_text(db)
            sql = ask({"question": r["question"], "evidence": r["evidence"]}, schemas[db])
            pred = execute(db, sql) if sql else {"ok": False, "error": "no query returned"}
            orig_sql = r["original_SQL"] if r["original_SQL"] is not None else r["SQL"]
            ref_o, ref_c = execute(db, orig_sql), execute(db, r["SQL"])
            rec = {"question_id": r["question_id"], "db_id": db, "sql": sql,
                   "vs_original": outcome(pred, ref_o), "vs_corrected": outcome(pred, ref_c),
                   "references_differ": outcome(ref_o, ref_c) != "correct"}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {run} [{i + 1}/{len(qs)}] {time.time() - t0:.0f} s", flush=True)
    R = [json.loads(l) for l in open(path, encoding="utf-8")]
    d = [x for x in R if x["references_differ"]]
    log(f"{time.strftime('%Y-%m-%d %H:%M')} {run}: {len(R)} questions; matches corrected {sum(x['vs_corrected'] == 'correct' for x in R)}, "
        f"original {sum(x['vs_original'] == 'correct' for x in R)} | where references differ ({len(d)}): "
        f"matches original {sum(x['vs_original'] == 'correct' for x in d)}, corrected {sum(x['vs_corrected'] == 'correct' for x in d)}")


def main() -> None:
    if len(sys.argv) > 2:
        for run in sys.argv[1:]:
            subprocess.call([sys.executable, __file__, run])
        return
    one(sys.argv[1])


if __name__ == "__main__":
    main()
