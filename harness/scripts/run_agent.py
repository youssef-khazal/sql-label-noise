"""Step 2: the agent with tools, on the same questions as the baseline.

    python scripts/run_agent.py              # development databases, needs Ollama + qwen3:8b
    python scripts/run_agent.py --split test
    python scripts/run_agent.py --scores     # scores only

Writes results/agent_<split>.jsonl (resumable, with the trace of every question) and
results/agent_<split>_scores.json, including the comparison with the baseline when it exists.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.agent import run  # noqa: E402
from sqlagent.db import ROOT, execute, questions  # noqa: E402
from sqlagent.llm import MODEL, TAG, THINK  # noqa: E402
from sqlagent.scoring import outcome  # noqa: E402


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["question_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--version", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    qs = questions(a.split)
    name = ("agent" if a.version == 1 else f"agent{a.version}") + TAG
    path = ROOT / "results" / f"{name}_{a.split}.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = load(path)
    if not a.scores:
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(qs):
                if q["question_id"] in done:
                    continue
                t1 = time.time()
                try:
                    out = run(q, version=a.version)
                except Exception as e:  # a network or model failure must not lose the run
                    print(f"[{i + 1}/{len(qs)}] failed: {e}")
                    continue
                gold = execute(q["db_id"], q["SQL"], timeout=300)
                pred = execute(q["db_id"], out["sql"]) if out["sql"] else None
                r = {"question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"],
                     "sql": out["sql"], "outcome": outcome(pred, gold), "steps": out["steps"], "trace": out["trace"],
                     "rows": len(pred["rows"]) if pred and pred["ok"] else None, "seconds": round(time.time() - t1, 1)}
                done[q["question_id"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{i + 1}/{len(qs)}] {q['db_id']} {r['outcome']} in {r['steps']} steps, {time.time() - t0:.0f} s")
    rs = [done[q["question_id"]] for q in qs if q["question_id"] in done]
    unscorable = sum(r["outcome"] == "unscorable" for r in rs)
    rs = [r for r in rs if r["outcome"] != "unscorable"]
    n = max(len(rs), 1)
    c = Counter(r["outcome"] for r in rs)
    res = {"model": MODEL, "reasoning": THINK, "split": a.split, "questions": len(qs), "answered": len(rs), "unscorable": unscorable,
           "correct": round(c["correct"] / n, 4), "silent_errors": round(c["wrong"] / n, 4),
           "visible_errors": round(c["error"] / n, 4), "no_answer": round(c["no_answer"] / n, 4),
           "mean_steps": round(sum(r["steps"] for r in rs) / n, 2),
           "median_seconds": sorted(r["seconds"] for r in rs)[len(rs) // 2] if rs else None}
    base = load(ROOT / "results" / f"baseline_{a.split}.jsonl")
    both = [(base[r["question_id"]]["outcome"], r["outcome"]) for r in rs if r["question_id"] in base]
    if both:
        res["vs_baseline"] = {"questions": len(both),
                              "baseline_correct": round(sum(b == "correct" for b, _ in both) / len(both), 4),
                              "agent_correct": round(sum(g == "correct" for _, g in both) / len(both), 4),
                              "fixed_by_agent": sum(b != "correct" and g == "correct" for b, g in both),
                              "broken_by_agent": sum(b == "correct" and g != "correct" for b, g in both)}
    if a.version > 1:
        v1 = load(ROOT / "results" / f"agent_{a.split}.jsonl")
        pair = [(v1[r["question_id"]]["outcome"], r["outcome"]) for r in rs if r["question_id"] in v1]
        if pair:
            res["vs_agent_v1"] = {"v1_correct": round(sum(b == "correct" for b, _ in pair) / len(pair), 4),
                                  "fixed": sum(b != "correct" and g == "correct" for b, g in pair),
                                  "broken": sum(b == "correct" and g != "correct" for b, g in pair)}
    (ROOT / "results" / f"{name}_{a.split}_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
