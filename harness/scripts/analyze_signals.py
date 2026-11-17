"""Step 3, analysis: which signals tell a right answer from a silently wrong one?

    python scripts/analyze_signals.py [--split dev]

Uses the saved runs only (no model needed). For the one-shot answer and for the agent's answer, each
signal is scored by its AUROC (0.5 = useless, 1 = perfect: the chance that a right answer gets a higher
score than a wrong one) and by the error rate that remains when only the most confident answers are kept.
Answers whose query failed are left out: the user sees those errors. Writes results/signals_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, execute  # noqa: E402
from sqlagent.scoring import signature  # noqa: E402


def load(name: str) -> dict:
    p = ROOT / "results" / name
    return {r["question_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} if p.exists() else {}


def auroc(scores: list[float], right: list[bool]) -> float | None:
    pos = [s for s, r in zip(scores, right) if r]
    neg = [s for s, r in zip(scores, right) if not r]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def risk_coverage(scores: list[float], right: list[bool], total: int) -> list[dict]:
    """Keep the answers with the highest scores; report the share of all questions answered and the share
    of those answers that are wrong. Ties are kept or dropped together."""
    out = []
    for thr in sorted(set(scores), reverse=True):
        kept = [r for s, r in zip(scores, right) if s >= thr]
        out.append({"threshold": round(thr, 3), "answered": round(len(kept) / total, 3),
                    "wrong_among_answered": round(1 - sum(kept) / len(kept), 3), "n": len(kept)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    split = ap.parse_args().split
    samples = load(f"samples_{split}.jsonl")
    out = {"split": split}
    # the majority result of the 5 attempts, and how many attempts share it
    vote = {}
    for qid, s in samples.items():
        sigs = [a["signature"] for a in s["attempts"] if a["signature"] != "ERROR"]
        if sigs:
            top, n = Counter(sigs).most_common(1)[0]
            vote[qid] = {"signature": top, "share": n / len(s["attempts"]),
                         "outcome": next(a["outcome"] for a in s["attempts"] if a["signature"] == top)}
    total = len(samples)
    v_right = [v["outcome"] == "correct" for v in vote.values()]
    out["majority_of_5_attempts"] = {
        "questions": total, "answered": round(len(vote) / total, 3),
        "correct_of_all": round(sum(v_right) / total, 3), "silent_errors_of_all": round((len(vote) - sum(v_right)) / total, 3),
        "agreement_auroc": auroc([v["share"] for v in vote.values()], v_right),
        "risk_coverage": risk_coverage([v["share"] for v in vote.values()], v_right, total)}

    for source in ("baseline", "agent"):
        ans, judge = load(f"{source}_{split}.jsonl"), load(f"judge_{source}_{split}.jsonl")
        ran = {q: r for q, r in ans.items() if r["outcome"] in ("correct", "wrong")}
        right = [r["outcome"] == "correct" for r in ran.values()]
        # fingerprints of the answers' results, computed once and kept (some wrong queries are slow)
        cache_path = ROOT / "results" / f"signatures_{source}_{split}.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        for q, r in ran.items():
            if str(q) not in cache:
                cache[str(q)] = signature(execute(r["db_id"], r["sql"], timeout=30))
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
        sig = {q: cache[str(q)] for q in ran}
        signals = {}
        # 1. how many of the 5 independent attempts returned the same result as this answer
        signals["agreement_with_5_attempts"] = [
            sum(a["signature"] == sig[q] for a in samples[q]["attempts"]) / 5 if q in samples else 0.0 for q in ran]
        # 2. the model judging the answer: +confidence if it says correct, -confidence if it says wrong
        signals["self_judge"] = [
            (judge[q]["confidence"] if judge[q]["says_correct"] else -judge[q]["confidence"]) if q in judge else 0.0 for q in ran]
        # 3. few rows returned is a weak sign of a precise answer; empty results are suspicious
        signals["result_not_empty"] = [float((r["rows"] or 0) > 0) for r in ran.values()]
        if source == "agent":
            signals["fewer_steps"] = [-float(r["steps"]) for r in ran.values()]
            signals["no_failed_query"] = [float(all(t.get("ok", True) for t in r["trace"])) for r in ran.values()]
            signals["answer_reads_tables"] = [float(bool(re.search(r"\bfrom\b", r["sql"], re.I))) for r in ran.values()]
        # 4. both simple signals together
        signals["agreement_plus_judge"] = [a + (j > 0) * 0.5 for a, j in zip(signals["agreement_with_5_attempts"], signals["self_judge"])]
        c = Counter(r["outcome"] for r in ans.values())
        res = {"questions": len(ans), "correct": round(c["correct"] / len(ans), 3),
               "silent_errors": round(c["wrong"] / len(ans), 3), "visible_errors": round(c["error"] / len(ans), 3),
               "auroc": {k: auroc(v, right) for k, v in signals.items()},
               "risk_coverage": {k: risk_coverage(signals[k], right, len(ans))
                                 for k in ("agreement_with_5_attempts", "self_judge", "agreement_plus_judge")}}
        if judge:
            js = [judge[q]["says_correct"] for q in ran if q in judge]
            jr = [ran[q]["outcome"] == "correct" for q in ran if q in judge]
            res["judge"] = {"judged": len(js), "says_correct": round(sum(js) / len(js), 3),
                            "right_answers_accepted": round(sum(a and b for a, b in zip(js, jr)) / max(sum(jr), 1), 3),
                            "wrong_answers_caught": round(sum((not a) and (not b) for a, b in zip(js, jr)) / max(len(jr) - sum(jr), 1), 3)}
        if source == "agent":
            const = [q for q, r in ran.items() if not re.search(r"\bfrom\b", r["sql"], re.I)]
            res["answers_that_only_restate_numbers"] = {"count": len(const), "correct": sum(ran[q]["outcome"] == "correct" for q in const)}
        out[source] = res
    (ROOT / "results" / f"signals_{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    brief = {k: ({kk: vv for kk, vv in v.items() if kk != "risk_coverage"} if isinstance(v, dict) else v) for k, v in out.items()}
    print(json.dumps(brief, indent=1))
    for k in ("baseline", "agent"):
        for s, rc in out[k]["risk_coverage"].items():
            print(k, s, [(r["threshold"], r["answered"], r["wrong_among_answered"]) for r in rc][:8])
    print("majority", [(r["threshold"], r["answered"], r["wrong_among_answered"]) for r in out["majority_of_5_attempts"]["risk_coverage"]])


if __name__ == "__main__":
    main()
