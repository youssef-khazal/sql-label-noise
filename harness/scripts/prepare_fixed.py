"""Step 10, before the GPU runs: carry every finished run over to the corrected benchmark (no GPU).

    python scripts/prepare_fixed.py

The corrected file (Arcwise-Plat-SQL) changes the reference query of 180 questions and the wording or
hint of 125. For a question whose text is identical, the model saw exactly the same input, so its
stored answer is kept and only scored again, against the corrected reference. Questions whose text
changed are left out of the new files: the GPU runs (with SQLAGENT_DATA=fixed) answer them afresh.
For runs without the hint, only the wording of the question matters.

Writes results/<run>_fix_<split>.jsonl for each run below (skipped if it already exists).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, execute, questions  # noqa: E402
from sqlagent.scoring import outcome  # noqa: E402

# (stored run, run on the corrected benchmark, the model saw the hint)
ANSWERS = [(f"{m}{t}", f"{m}{t}_fix", "nohint" not in t)
           for m, tags in (("baseline", ["", "_coder", "_think", "_nohint", "_think_nohint", "_desc", "_desc_nohint", "_think_desc_nohint"]),
                           ("agent2", ["", "_coder", "_think", "_nohint", "_desc", "_desc_nohint"]))
           for t in tags]
SAMPLES = [("samples", "samples_fix"), ("samples_think", "samples_think_fix")]
JUDGES = [("judge_agent2", "judge_agent2_fix_fix"),                       # normal judge of the main agent
          ("judge_agent2_think", "judge_agent2_think_fix_fix"),           # normal judge of the strongest agent
          ("judge_agent2_think_think", "judge_agent2_think_fix_think_fix")]  # reasoning judge of the strongest agent


def w(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def main() -> None:
    res = ROOT / "results"
    gold_cache: dict = {}
    pred_cache: dict = {}

    def gold(q):
        if q["question_id"] not in gold_cache:
            gold_cache[q["question_id"]] = execute(q["db_id"], q["SQL"], timeout=300)
        return gold_cache[q["question_id"]]

    def pred(db_id, sql):
        if not sql:
            return None
        if (db_id, sql) not in pred_cache:
            pred_cache[(db_id, sql)] = execute(db_id, sql)
        return pred_cache[(db_id, sql)]

    for split in ("dev", "test"):
        orig = {q["question_id"]: q for q in questions(split, fixed=False)}
        fixed = {q["question_id"]: q for q in questions(split, fixed=True)}
        same_q = {i for i in orig if w(orig[i]["question"]) == w(fixed[i]["question"])}
        same_qe = {i for i in same_q if w(orig[i]["evidence"]) == w(fixed[i]["evidence"])}
        jobs = [(a, b, hint, "answers") for a, b, hint in ANSWERS] + [(a, b, True, "samples") for a, b in SAMPLES] \
            + [(a, b, True, "judge") for a, b in JUDGES]
        for src, dst, hint, kind in jobs:
            sp, dp = res / f"{src}_{split}.jsonl", res / f"{dst}_{split}.jsonl"
            if not sp.exists() or dp.exists():
                continue
            keep = same_qe if hint else same_q
            out, n = [], 0
            for line in sp.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                qid = r["question_id"]
                if qid not in keep:
                    continue
                g = gold(fixed[qid])
                if kind == "answers":   # a one-shot run without a query counts as a visible error, as in the original files
                    p = pred(r["db_id"], r["sql"])
                    if p is None and not src.startswith("agent"):
                        p = {"ok": False, "error": "no query returned"}
                    r["outcome"] = outcome(p, g)
                elif kind == "samples":
                    for a in r["attempts"]:
                        a["outcome"] = outcome(pred(r["db_id"], a["sql"]), g)
                else:   # judge: its verdict stands, the truth it is compared with changes (filled below)
                    r["outcome"] = None
                r["carried_over"] = True
                out.append(r)
                n += 1
            if kind == "judge":   # outcome of the judged answer, scored against the corrected reference
                answers_name = {"judge_agent2": "agent2_fix", "judge_agent2_think": "agent2_think_fix",
                                "judge_agent2_think_think": "agent2_think_fix"}[src]
                fx = {json.loads(l)["question_id"]: json.loads(l)
                      for l in (res / f"{answers_name}_{split}.jsonl").read_text(encoding="utf-8").splitlines()}
                out = [dict(r, outcome=fx[r["question_id"]]["outcome"]) for r in out
                       if r["question_id"] in fx and fx[r["question_id"]]["outcome"] in ("correct", "wrong")]
            dp.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
            print(f"{dst}_{split}: {len(out)} carried over, the rest is answered by the GPU run")
    print("done")


if __name__ == "__main__":
    main()
