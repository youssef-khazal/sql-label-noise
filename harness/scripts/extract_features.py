"""Step 3: describe every answer with cheap, model-free features (no GPU).

    python scripts/extract_features.py [--split dev]

For the one-shot answer and the agent's answer of each question: the shape of the result (rows, columns,
empty, NULLs, duplicate rows), the shape of the query (joins, DISTINCT, LIMIT, sub-queries, length), how
much of the hint's wording the query uses, agreement with the five independent attempts, the model's own
verdict, and what the agent did on the way. Resumable. Writes results/features<tag>_<split>.json
(SQLAGENT_TAG picks matching attempts, verdicts and feature files, for the reasoning-mode version).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, execute, questions  # noqa: E402
from sqlagent.llm import TAG, hint  # noqa: E402
from sqlagent.scoring import signature  # noqa: E402


def load(name: str) -> dict:
    p = ROOT / "results" / name
    return {r["question_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} if p.exists() else {}


def hint_terms(evidence: str) -> list[str]:
    """Quoted values and column-like words of the hint, e.g. 'EUR', Currency."""
    quoted = re.findall(r"'([^']+)'", evidence or "")
    idents = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|>|<|LIKE|IN\b)", evidence or "", flags=re.I)
    return [t.lower() for t in quoted + idents if len(t) > 1]


def describe(q: dict, sql: str) -> dict:
    res = execute(q["db_id"], sql, timeout=30)
    rows = res["rows"] if res["ok"] else []
    low = sql.lower()
    terms = hint_terms(hint(q))   # without the hint (SQLAGENT_NOHINT=1) there is nothing to match
    return {"signature": signature(res), "rows": len(rows), "columns": len(res["columns"]) if res["ok"] else 0,
            "empty": len(rows) == 0, "has_null": any(v is None for r in rows[:2000] for v in r),
            "has_duplicates": len(set(rows)) < len(rows), "single_value": len(rows) == 1 and len(rows[0]) == 1,
            "joins": len(re.findall(r"\bjoin\b", low)), "distinct": "distinct" in low, "limit": bool(re.search(r"\blimit\b", low)),
            "subqueries": max(low.count("select") - 1, 0), "group_by": "group by" in low, "length": len(sql),
            "reads_tables": bool(re.search(r"\bfrom\b", low)),
            "hint_terms": len(terms), "hint_terms_used": (sum(t in low for t in terms) / len(terms)) if terms else 1.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--sources", nargs="+", default=["baseline", "agent", "agent2"])
    a = ap.parse_args()
    split = a.split
    path = ROOT / "results" / f"features{TAG}_{split}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    samples = load(f"samples{TAG}_{split}.jsonl")
    for source in a.sources:
        ans, judge = load(f"{source}_{split}.jsonl"), load(f"judge_{source}{TAG}_{split}.jsonl")
        for q in questions(split):
            qid = q["question_id"]
            key = f"{source}:{qid}"
            if key in out or qid not in ans or ans[qid]["outcome"] not in ("correct", "wrong"):
                continue
            r = ans[qid]
            f = describe(q, r["sql"])
            att = samples.get(qid, {}).get("attempts", [])
            f.update({"source": source, "question_id": qid, "db_id": q["db_id"], "difficulty": q["difficulty"],
                      "right": r["outcome"] == "correct",
                      "agreement": sum(a["signature"] == f["signature"] for a in att) / max(len(att), 1),
                      "attempts_distinct": len({a["signature"] for a in att}),
                      "attempts_failed": sum(a["signature"] == "ERROR" for a in att) / max(len(att), 1),
                      "judge_says_correct": judge[qid]["says_correct"] if qid in judge else None,
                      "judge_confidence": judge[qid]["confidence"] if qid in judge else None})
            if source.startswith("agent"):
                f.update({"steps": r["steps"], "failed_queries": sum(t.get("ok") is False for t in r["trace"]),
                          "value_lookups": sum(t["action"] == "values" for t in r["trace"]),
                          "fallback": any(t["action"] == "fallback" for t in r["trace"])})
            out[key] = f
            path.write_text(json.dumps(out), encoding="utf-8")
    print(len(out), "answers described")


if __name__ == "__main__":
    main()
