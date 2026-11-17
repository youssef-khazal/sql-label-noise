"""Builds the data of the results explorer (demo/explorer.html) from the stored runs (no GPU).

    python scripts/build_explorer.py

For each of the 231 scorable test questions: the question and hint, the reference queries (original and
corrected) with a preview of their results, every main setup's query and outcome on both answer keys, and
the frozen abstention models' probability and decision. Writes demo/explorer_data.json and the page
demo/explorer.html (from demo/explorer_template.html).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlagent.db import ROOT, execute, questions  # noqa: E402

SETUPS = [("baseline", "One-shot query"), ("agent2", "Agent"), ("baseline_coder", "Code model, one-shot"),
          ("baseline_think", "Reasoning, one-shot"), ("agent2_think", "Reasoning, agent"),
          ("agent2_nohint", "Agent, no hint"), ("baseline_think_desc_nohint", "Reasoning + dictionary, no hint")]
CACHE = ROOT / "results" / "explorer_cache.json"


def load(name: str) -> dict:
    p = ROOT / "results" / f"{name}.jsonl"
    return {r["question_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} if p.exists() else {}


def preview(db: str, sql: str, cache: dict) -> dict:
    key = db + "\n" + sql
    if key not in cache:
        try:
            r = execute(db, sql, timeout=20)
        except Exception as e:   # e.g. several statements in one query
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        cache[key] = ({"ok": True, "columns": r["columns"], "rows": [[str(v)[:60] for v in row] for row in r["rows"][:6]],
                       "total": len(r["rows"])} if r["ok"] else {"ok": False, "error": r["error"][:200]})
    return cache[key]


def probabilities(tag: str, nohint: bool, source: str, model: str) -> dict:
    os.environ["SQLAGENT_TAG"], os.environ["SQLAGENT_NOHINT"] = tag, "1" if nohint else "0"
    for m in [k for k in list(sys.modules) if k.startswith("sqlagent") or k == "fit_abstention"]:
        del sys.modules[m]
    from fit_abstention import predict, table
    m = json.loads((ROOT / "results" / model).read_text())
    feats = json.loads((ROOT / "results" / f"features{tag}_test.json").read_text())
    ids = [f["question_id"] for f in feats.values() if f["source"] == source]
    X, _, _, _ = table("test", source)
    p = predict(m, X)
    cut = m["dev_leave_one_database_out"]["at_cutoffs"]["answer_20pct"]["cutoff"]
    return {i: {"p": round(float(v), 3), "answer": bool(v >= cut)} for i, v in zip(ids, p)}, round(float(cut), 3)


def main() -> None:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    orig = {q["question_id"]: q for q in questions("test", fixed=False)}
    fixed = {q["question_id"]: q for q in questions("test", fixed=True)}
    runs = {s: (load(f"{s}_test"), load(f"{s}_fix_test")) for s, _ in SETUPS}
    p_main, cut_main = probabilities("", False, "agent2", "abstention_agent2.json")
    p_nohint, cut_nohint = probabilities("_nohint", True, "agent2_nohint", "abstention_agent2_nohint_nohint.json")
    out = []
    try:
        for qid, q in orig.items():
            if runs["baseline"][0][qid]["outcome"] == "unscorable":
                continue
            f = fixed[qid]
            item = {"id": qid, "db": q["db_id"], "difficulty": q["difficulty"], "question": q["question"], "hint": q["evidence"],
                    "ref": {"sql": q["SQL"], "result": preview(q["db_id"], q["SQL"], cache)},
                    "fixed": None, "answers": {}}
            if f["SQL"].strip() != q["SQL"].strip() or f["question"] != q["question"] or f["evidence"] != q["evidence"]:
                item["fixed"] = {"sql": f["SQL"], "result": preview(q["db_id"], f["SQL"], cache),
                                 "question": f["question"] if f["question"] != q["question"] else None,
                                 "hint": f["evidence"] if f["evidence"] != q["evidence"] else None}
            for s, _ in SETUPS:
                o, fx = runs[s]
                if qid not in o:
                    continue
                a = {"sql": o[qid]["sql"], "outcome": o[qid]["outcome"],
                     "fixed_outcome": fx[qid]["outcome"] if qid in fx else None,
                     "fixed_sql": fx[qid]["sql"] if qid in fx and not fx[qid].get("carried_over") and fx[qid]["sql"] != o[qid]["sql"] else None}
                if s in ("agent2", "agent2_think"):
                    a["result"] = preview(q["db_id"], o[qid]["sql"], cache) if o[qid]["sql"] else None
                    a["steps"] = o[qid].get("steps")
                if s == "agent2" and qid in p_main:
                    a["checker"] = p_main[qid]
                if s == "agent2_nohint" and qid in p_nohint:
                    a["checker"] = p_nohint[qid]
                item["answers"][s] = a
            out.append(item)
    finally:
        CACHE.write_text(json.dumps(cache), encoding="utf-8")
    data = {"setups": [{"id": s, "name": n} for s, n in SETUPS], "thresholds": {"agent2": cut_main, "agent2_nohint": cut_nohint},
            "questions": out}
    (ROOT / "demo" / "explorer_data.json").write_text(json.dumps(data), encoding="utf-8")
    page = (ROOT / "demo" / "explorer_template.html").read_text(encoding="utf-8").replace(
        "/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    (ROOT / "demo" / "explorer.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
        'initial-scale=1,viewport-fit=cover"></head><body>\n' + page + "\n</body></html>\n", encoding="utf-8")
    print(len(out), "questions;", round((ROOT / "demo" / "explorer_data.json").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
