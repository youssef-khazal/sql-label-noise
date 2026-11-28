"""Recompute the headline numbers of REPORT.md, README.md and the walkthrough directly from the raw
per-question result files (harness/results/*.jsonl, data/labels_check.jsonl, logs), independently of
scripts/summary.py, and compare them with the values the documents state. Prints one line per check.

    python scripts/check_numbers.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "harness" / "results"


def rows(name):
    return [json.loads(l) for l in (R / name).read_text(encoding="utf-8").splitlines()]


def rates(tag, key, split="test"):
    t = (f"_{tag}" if tag else "") + ("_fix" if key == "fixed" else "")
    rs = [r for r in rows(f"baseline{t}_{split}.jsonl") if r["outcome"] != "unscorable"]
    n = len(rs)
    return {o: 100 * sum(r["outcome"] == k for r in rs) / n for o, k in (("c", "correct"), ("s", "wrong"), ("v", "error"))}, n


def arm(tags, key, split="test"):
    out = [rates(t, key, split)[0] for t in tags]
    return {k: sum(o[k] for o in out) / len(out) for k in "csv"}


CHECKS = []


def check(label, value, stated, tol=0.1):
    # tolerance 0.1: summary.py rounds each run to one decimal before averaging the runs of an arm
    ok = abs(value - stated) <= tol
    CHECKS.append(ok)
    print(f"{'OK ' if ok else 'MISMATCH'} {label}: recomputed {value:.2f}, stated {stated}")


def main():
    B, C, D = [f"b{i}" for i in range(1, 7)], [f"c{i}" for i in range(1, 7)], ["d1", "d2", "d3"]
    E = ["e1", "e2", "e3"]
    stated = {  # test, corrected key: correct, silent, visible (REPORT section 6, README, walkthrough Part 6)
        "A": (["a"], (35.5, 35.5, 29.0)), "B": (B, (47.1, 30.7, 22.1)), "C": (C, (48.9, 26.8, 24.3)),
        "E": (E, (45.2, 28.0, 26.8)), "Coder 7B": (["coder"], (52.4, 26.8, 20.8)),
        "D": (D, (52.7, 33.0, 14.3)), "OmniSQL": (["omnisql"], (55.8, 33.3, 10.8)), "8B": ([""], (41.1, 39.4, 19.5))}
    for name, (tags, vals) in stated.items():
        a = arm(tags, "fixed")
        for k, v in zip("csv", vals):
            check(f"test corrected {name} {k}", a[k], v)
    stated_o = {"A": (["a"], (34.6, 35.5, 29.9)), "B": (B, (48.4, 29.0, 22.6)), "C": (C, (46.0, 29.3, 24.7)),
                "D": (D, (51.4, 33.6, 15.0)), "OmniSQL": (["omnisql"], (51.1, 38.1, 10.8)), "8B": ([""], (38.5, 42.4, 19.0))}
    for name, (tags, vals) in stated_o.items():
        a = arm(tags, "original")
        for k, v in zip("csv", vals):
            check(f"test original {name} {k}", a[k], v)
    n = rates("a", "fixed")[1]
    check("test questions scored", n, 231, 0)
    b, c = arm(B, "fixed"), arm(C, "fixed")
    check("C-B silent, test corrected", c["s"] - b["s"], -3.9)
    check("C-B correct, test corrected", c["c"] - b["c"], 1.7)
    bo, co = arm(B, "original"), arm(C, "original")
    check("B-C correct, original key, test", bo["c"] - co["c"], 2.3)
    check("key gap B minus C, test", (bo["c"] - b["c"]) - (co["c"] - c["c"]), 4.0)
    d = arm(D, "fixed")
    check("D-C silent, test", d["s"] - c["s"], 6.2)
    check("D-B correct, test", d["c"] - b["c"], 5.6)
    e = arm([""], "fixed")
    check("C-8B silent, test", c["s"] - e["s"], -12.6)
    check("C-8B correct, test", c["c"] - e["c"], 7.7)
    # development + test pooled (497 questions)
    def pooled(tags):
        tot = {"s": 0, "c": 0}
        for t in tags:
            for sp in ("dev", "test"):
                rs = [r for r in rows(f"baseline_{t}_fix_{sp}.jsonl") if r["outcome"] != "unscorable"]
                tot["s"] += sum(r["outcome"] == "wrong" for r in rs)
                tot["c"] += sum(r["outcome"] == "correct" for r in rs)
        return {k: 100 * v / (497 * len(tags)) for k, v in tot.items()}
    pb, pc = pooled(B), pooled(C)
    check("C-B silent, dev+test", pc["s"] - pb["s"], -5.0)
    check("C-B correct, dev+test", pc["c"] - pb["c"], 2.6)
    pe, pd = pooled(E), pooled(D)
    check("E-B silent, dev+test", pe["s"] - pb["s"], -2.7)
    check("C-E silent, dev+test", pc["s"] - pe["s"], -2.3)
    check("D-C silent, dev+test", pd["s"] - pc["s"], 7.4)
    check("B silent errors, run totals", sum(pooled([t])["s"] * 4.97 for t in B), 1043, 1.5)
    check("C silent errors, run totals", sum(pooled([t])["s"] * 4.97 for t in C), 893, 1.5)
    # data checks
    L = [json.loads(l) for l in (ROOT / "data" / "labels_check.jsonl").read_text(encoding="utf-8").splitlines()]
    check("BIRD-Platinum questions", len(L), 2462, 0)
    check("original queries failing", sum(not x["B_run"]["ok"] for x in L), 41, 0)
    check("corrected queries failing", sum(not x["C_run"]["ok"] for x in L), 0, 0)
    check("different results B vs C", sum(x["B_run"].get("result_hash") != x["C_run"].get("result_hash") for x in L), 930, 0)
    check("SQL changed (experts edited the query)", sum(x["changed"]["SQL"] for x in L), 1283, 0)
    tr = [x for x in L if x["platinum_split"] == "train" and x["db_id"] != "works_cycles"]
    check("training questions", len(tr), 1976, 0)
    # held-out: references differ
    for t, (o, cc) in {"a": (19, 43), "b1": (34, 50), "c1": (29, 71), "d1": (39, 57), "e1": (31, 68), "c6": (26, 69)}.items():
        H = rows(f"heldout_{t}.jsonl")
        dd = [h for h in H if h["references_differ"]]
        check(f"held-out {t} differ n", len(dd), 153, 0)
        check(f"held-out {t} matches original", sum(h["vs_original"] == "correct" for h in dd), o, 0)
        check(f"held-out {t} matches corrected", sum(h["vs_corrected"] == "correct" for h in dd), cc, 0)
    # agent, test corrected key
    for t, v in {"a": 46.8, "c1": 55.8, "b1": 46.3}.items():
        s = json.loads((R / f"agent2_{t}_fix_test_scores.json").read_text())
        check(f"agent {t} correct", 100 * s["correct"], v)
    s = json.loads((R / "agent2_c1_fix_test_scores.json").read_text())
    check("agent c1 silent", 100 * s["silent_errors"], 25.5)
    # T-alias crashes (B, three runs)
    tot = al = 0
    for t in B:
        for r in rows(f"baseline_{t}_fix_test.jsonl"):
            if r["outcome"] == "error":
                tot += 1
                al += bool(re.search(r"no such column: T\d+\.", r["error"] or ""))
    check("B T-alias crashes", al, 212, 0)
    check("B visible errors (6 runs)", tot, 307, 0)
    # trainable parameters
    log = (ROOT / "logs" / "smoke_8192.log").read_text(encoding="utf-8")
    m = re.search(r"Trainable parameters = ([\d,]+)", log)
    if m:
        check("trainable parameters", int(m.group(1).replace(",", "")), 33030144, 0)
    print(f"\n{sum(CHECKS)} of {len(CHECKS)} checks match")


if __name__ == "__main__":
    main()
