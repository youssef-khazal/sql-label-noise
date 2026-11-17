"""Step 8B: does a vote between attempts give better answers than the one-shot answer? (no GPU)

    python scripts/voting.py                     # without reasoning: baseline + samples
    SQLAGENT_TAG=_think python scripts/voting.py # with reasoning: baseline_think + samples_think

For each question the candidates are the one-shot answer and the five independent attempts. Queries that
fail do not vote. The result returned most often wins; a tie goes to the one-shot answer when it is among
the tied results, otherwise to the earliest attempt. If every candidate fails, the answer is a visible
error. The vote is scored like any other answer: correct, silent error or visible error.
Writes results/voting<tag>.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, execute, questions  # noqa: E402
from sqlagent.llm import TAG  # noqa: E402
from sqlagent.scoring import signature  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_summary import ci, load, sign_test  # noqa: E402

NAMES = {"correct": "correct", "wrong": "silent_errors", "error": "visible_errors"}


def answer_signatures(split: str, answers: dict) -> dict:
    """Result fingerprint of each one-shot answer, from the feature file when it is there."""
    p = ROOT / "results" / f"features{TAG}_{split}.json"
    known = {f["question_id"]: f["signature"] for f in json.loads(p.read_text()).values()
             if f["source"] == "baseline" + TAG} if p.exists() else {}
    out = {}
    for qid, r in answers.items():
        if r["outcome"] == "error" or not r["sql"]:
            out[qid] = "ERROR"
        elif qid in known:
            out[qid] = known[qid]
        else:
            q = QS[qid]
            out[qid] = signature(execute(q["db_id"], r["sql"], timeout=30))
    return out


def main() -> None:
    rng = np.random.default_rng(0)
    res = {}
    for split in ("dev", "test"):
        global QS
        QS = {q["question_id"]: q for q in questions(split)}
        answers = {q: r for q, r in load(f"baseline{TAG}_{split}.jsonl").items() if r["outcome"] != "unscorable"}
        samples = load(f"samples{TAG}_{split}.jsonl")
        if not answers or not samples:
            continue
        sigs = answer_signatures(split, answers)
        one, vote = [], []
        for qid, r in answers.items():
            if qid not in samples:
                continue
            cands = [(sigs[qid], r["outcome"])] + [(a["signature"], a["outcome"]) for a in samples[qid]["attempts"]]
            ok = [c for c in cands if c[0] != "ERROR"]
            if not ok:
                chosen = "error"
            else:
                count = Counter(s for s, _ in ok)
                top = max(count.values())
                tied = [s for s in count if count[s] == top]
                pick = cands[0][0] if cands[0][0] in tied else next(s for s, _ in ok if s in tied)
                chosen = next(o for s, o in ok if s == pick)
            one.append(r["outcome"])
            vote.append(chosen)
        out = {"questions": len(one)}
        for name, o in (("one_shot", one), ("vote", vote)):
            out[name] = {NAMES[k]: {"share": round(o.count(k) / len(o), 3), "ci95": ci([x == k for x in o], rng)} for k in NAMES}
        fixed = sum(a != "correct" and b == "correct" for a, b in zip(one, vote))
        broken = sum(a == "correct" and b != "correct" for a, b in zip(one, vote))
        diff = [(b == "correct") - (a == "correct") for a, b in zip(one, vote)]
        sil = [(b == "wrong") - (a == "wrong") for a, b in zip(one, vote)]
        out["vote_vs_one_shot"] = {"fixed": fixed, "broken": broken, "gain_in_correct": round(float(np.mean(diff)), 3),
                                   "gain_ci95": ci(diff, rng), "sign_test_p": sign_test(fixed, broken),
                                   "change_in_silent_errors": round(float(np.mean(sil)), 3), "change_ci95": ci(sil, rng)}
        res[split] = out
    (ROOT / "results" / f"voting{TAG}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


QS: dict = {}

if __name__ == "__main__":
    main()
