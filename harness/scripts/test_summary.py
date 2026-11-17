"""Step 4: the test results in one place, with uncertainty (no GPU).

    python scripts/test_summary.py [--split test]

Shares of correct / silently wrong / failed answers with 95% bootstrap intervals (questions re-drawn
2,000 times), paired comparisons between methods (questions fixed and broken, exact sign test), and the
abstention model at its frozen cut-offs with intervals. Writes results/summary_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_abstention import auroc, predict, table  # noqa: E402

SOURCES = ["baseline", "agent", "agent2"]


def load(name: str) -> dict:
    p = ROOT / "results" / name
    return {r["question_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} if p.exists() else {}


def ci(values, rng, stat=np.mean):
    v = np.asarray(values, dtype=float)
    b = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]
    return [round(float(np.quantile(b, 0.025)), 3), round(float(np.quantile(b, 0.975)), 3)]


def sign_test(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4) if n else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    split = ap.parse_args().split
    rng = np.random.default_rng(0)
    runs = {s: {q: r for q, r in load(f"{s}_{split}.jsonl").items() if r["outcome"] != "unscorable"} for s in SOURCES}
    out = {"split": split, "outcomes": {}, "paired": {}, "abstention": {}}
    for s, rs in runs.items():
        if not rs:
            continue
        o = [r["outcome"] for r in rs.values()]
        out["outcomes"][s] = {"questions": len(o), **{k: {"share": round(o.count(v) / len(o), 3), "ci95": ci([x == v for x in o], rng)}
                                                      for k, v in (("correct", "correct"), ("silent_errors", "wrong"), ("visible_errors", "error"))}}
    for a, b in (("baseline", "agent2"), ("baseline", "agent"), ("agent", "agent2")):
        common = [q for q in runs[a] if q in runs[b]]
        if not common:
            continue
        fixed = sum(runs[a][q]["outcome"] != "correct" and runs[b][q]["outcome"] == "correct" for q in common)
        broken = sum(runs[a][q]["outcome"] == "correct" and runs[b][q]["outcome"] != "correct" for q in common)
        diff = [(runs[b][q]["outcome"] == "correct") - (runs[a][q]["outcome"] == "correct") for q in common]
        out["paired"][f"{a}_to_{b}"] = {"fixed": fixed, "broken": broken, "gain_in_correct": round(float(np.mean(diff)), 3),
                                        "gain_ci95": ci(diff, rng), "sign_test_p": sign_test(fixed, broken)}
    for s in SOURCES:
        mp = ROOT / "results" / f"abstention_{s}.json"
        if not mp.exists() or not runs[s]:
            continue
        m = json.loads(mp.read_text())
        X, y, _, total = table(split, s)
        total = len(runs[s])      # questions that can be scored
        p = predict(m, X)
        idx = np.arange(len(y))
        res = {"answers_that_ran": len(y), "wrong_among_all_that_ran": round(float(1 - y.mean()), 3),
               "auroc": round(auroc(p, y), 3),
               "auroc_ci95": [round(float(np.quantile(b, q)), 3) for b in [[auroc(p[i], y[i]) for i in (rng.choice(idx, len(idx)) for _ in range(1000))]] for q in (0.025, 0.975)],
               "cutoffs": {}}
        for name, c in m["dev_leave_one_database_out"]["at_cutoffs"].items():
            keep = p >= c["cutoff"]
            wrong = 1 - y[keep]
            res["cutoffs"][name] = {"answered": round(float(keep.sum() / total), 3), "n": int(keep.sum()), "wrong": int(wrong.sum()),
                                    "wrong_among_answered": round(float(wrong.mean()), 3), "ci95": ci(wrong, rng),
                                    "development": {"answered": c["answered"], "wrong_among_answered": c["wrong_among_answered"]}}
        out["abstention"][s] = res
    (ROOT / "results" / f"summary_{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
