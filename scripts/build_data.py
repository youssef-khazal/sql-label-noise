"""Build the two training sets from BIRD-Platinum: B = original BIRD question, hint and query;
C = the experts' corrected question, hint and query. Same 2,462 questions, same prompt as the evaluation.

Also runs every original and corrected query on its database (read-only, 120 s limit) so that broken
labels are known before training. Resumable: finished questions are cached in data/build_cache.jsonl.

Outputs: data/train_B_original.jsonl, data/train_C_corrected.jsonl (one chat example per line),
data/labels_check.jsonl (per question: which fields changed, whether each query runs, row counts),
logs/build_data.log.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prompt  # noqa: E402

RAW = ROOT / "data" / "raw" / "bird_platinum"
CACHE = ROOT / "data" / "build_cache.jsonl"
LOG = ROOT / "logs" / "build_data.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def run(db_id: str, sql: str, limit_s: float = 120.0) -> dict:
    con = prompt.connect(db_id)
    start = time.time()
    con.set_progress_handler(lambda: 1 if time.time() - start > limit_s else 0, 10_000)
    try:
        rows = con.execute(sql).fetchall()
        digest = hashlib.sha1(repr(sorted(set(map(repr, rows)))).encode()).hexdigest()[:16]
        return {"ok": True, "rows": len(rows), "result_hash": digest, "secs": round(time.time() - start, 2)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200], "secs": round(time.time() - start, 2)}
    finally:
        con.close()


def run_both(db_id: str, sql: str) -> tuple[dict, dict]:
    """Run the query as written and as joined onto one line (the training target); skip the second
    run when joining changes nothing."""
    first = run(db_id, sql)
    if prompt.one_line(sql) == sql.strip().rstrip(";").strip():
        return first, first
    return first, run(db_id, prompt.one_line(sql))


def main(max_seconds: float = float("inf")) -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    rows = []
    for split in ("train", "val"):
        for r in json.load(open(RAW / f"bird-verified-{split}.json", encoding="utf-8")):
            r["platinum_split"] = split
            rows.append(r)
    done = {}
    if CACHE.exists():
        for line in open(CACHE, encoding="utf-8"):
            d = json.loads(line)
            done[d["question_id"]] = d
    log(f"{len(rows)} questions, {len(done)} already built")
    schemas: dict[str, str] = {}
    start = time.time()
    with open(CACHE, "a", encoding="utf-8") as cache:
        for r in rows:
            if r["question_id"] in done:
                continue
            if len(done) % 100 == 0:
                log(f"  {len(done)} / {len(rows)} built, {time.time() - start:.0f} s")
            if time.time() - start > max_seconds:
                log("time budget reached; run again to continue")
                return
            db = r["db_id"]
            if db not in schemas:
                schemas[db] = prompt.schema_text(db)
            orig = {k: (r[f"original_{k}"] if r[f"original_{k}"] is not None else r[k]) for k in ("question", "evidence", "SQL")}
            corr = {k: r[k] for k in ("question", "evidence", "SQL")}
            d = {
                "question_id": r["question_id"], "db_id": db, "platinum_split": r["platinum_split"],
                "grading_method": r["grading_method"].strip(),
                "changed": {k: r[f"original_{k}"] is not None and prompt.one_line(r[f"original_{k}"] or "") != prompt.one_line(r[k] or "")
                            for k in ("question", "evidence", "SQL")},
                "B": {"user": prompt.user_message(schemas[db], orig["question"], orig["evidence"]), "assistant": prompt.target(orig["SQL"]),
                      **dict(zip(("run", "run_one_line"), run_both(db, orig["SQL"])))},
                "C": {"user": prompt.user_message(schemas[db], corr["question"], corr["evidence"]), "assistant": prompt.target(corr["SQL"]),
                      **dict(zip(("run", "run_one_line"), run_both(db, corr["SQL"])))},
            }
            cache.write(json.dumps(d, ensure_ascii=False) + "\n")
            cache.flush()
            done[d["question_id"]] = d
    log(f"all {len(done)} built; writing outputs")
    for arm, name in (("B", "train_B_original"), ("C", "train_C_corrected")):
        with open(ROOT / "data" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                d = done[r["question_id"]]
                f.write(json.dumps({"question_id": d["question_id"], "db_id": d["db_id"], "platinum_split": d["platinum_split"],
                                    "messages": [{"role": "user", "content": d[arm]["user"]},
                                                 {"role": "assistant", "content": d[arm]["assistant"]}]}, ensure_ascii=False) + "\n")
    with open(ROOT / "data" / "labels_check.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            d = done[r["question_id"]]
            f.write(json.dumps({k: d[k] for k in ("question_id", "db_id", "platinum_split", "grading_method", "changed")}
                               | {f"{a}_{k}": d[a][k] for a in "BC" for k in ("run", "run_one_line")}, ensure_ascii=False) + "\n")
    log("done")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else float("inf"))
