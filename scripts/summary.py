"""Summary of one split for every model, both answer keys, from the result files (no GPU).

    python scripts/summary.py dev        (or test)
Per model and key: correct / silent / visible errors (one-shot); among answers that ran: share whose five
attempts all agree with it, AUROC of agreement alone, of the model's verdict alone, verdict approval rate,
share of silent errors that are "confidently wrong" (all five attempts agree and the verdict approves);
the checker's AUROC (development: leaving one database out; test: frozen model). Arm means for B and C.
Writes results/summary_<split>.json and prints a table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "harness" / "results"
MODELS = ["a", "b1", "b2", "b3", "b4", "b5", "b6", "c1", "c2", "c3", "c4", "c5", "c6", "e1", "e2", "e3", "d1", "d2", "d3", "omnisql"]


def lines(name):
    p = R / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else None


def auroc(score, y):
    pos = [s for s, t in zip(score, y) if t]
    neg = [s for s, t in zip(score, y) if not t]
    if not pos or not neg:
        return None
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(w / (len(pos) * len(neg)), 3)


def one(model: str, key: str, split: str) -> dict | None:
    t = f"_{model}" + ("_fix" if key == "fixed" else "")
    ans = lines(f"baseline{t}_{split}.jsonl")
    if ans is None:
        return None
    ans = [r for r in ans if r["outcome"] != "unscorable"]
    n = len(ans)
    out = {k: round(100 * sum(r["outcome"] == o for r in ans) / n, 1) for k, o in (("correct", "correct"), ("silent", "wrong"), ("visible", "error"))}
    out["n"] = n
    feats = json.loads((R / f"features{t}_{split}.json").read_text()) if (R / f"features{t}_{split}.json").exists() else {}
    rows = [f for f in feats.values() if f["source"] == f"baseline{t}"]
    if rows:
        y = [f["right"] for f in rows]
        agree = [f["agreement"] for f in rows]
        verdict = [(f["judge_confidence"] or 50) / 100 if f["judge_says_correct"] else 1 - (f["judge_confidence"] or 50) / 100
                   if f["judge_says_correct"] is not None else 0.5 for f in rows]
        silent = [f for f in rows if not f["right"]]
        out |= {
            "ran": len(rows),
            "all5_agree_pct": round(100 * sum(a == 1.0 for a in agree) / len(rows), 1),
            "auroc_agreement": auroc(agree, y),
            "auroc_verdict": auroc(verdict, y),
            "verdict_approves_pct": round(100 * sum(bool(f["judge_says_correct"]) for f in rows) / len(rows), 1),
            "confidently_wrong_pct_of_silent": round(100 * sum(f["agreement"] == 1.0 and bool(f["judge_says_correct"]) for f in silent) / max(len(silent), 1), 1),
        }
    ab = R / f"abstention_baseline{t}{t}.json"
    if ab.exists():
        m = json.loads(ab.read_text())
        if split == "dev":
            out["auroc_checker"] = m["dev_leave_one_database_out"]["auroc"]
            out["checker_20pct_wrong"] = m["dev_leave_one_database_out"]["at_cutoffs"]["answer_20pct"]["wrong_among_answered"]
    abt = R / f"abstention_baseline{t}{t}_test.json"
    if split == "test" and abt.exists():
        m = json.loads(abt.read_text())
        out["auroc_checker"] = m.get("auroc")
        out["checker_20pct_wrong"] = m.get("at_frozen_cutoffs", {}).get("answer_20pct", {}).get("wrong_among_answered")
        out["checker_20pct_answered"] = m.get("at_frozen_cutoffs", {}).get("answer_20pct", {}).get("answered")
    return out


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    res = {}
    for key in ("original", "fixed"):
        res[key] = {m: one(m, key, split) for m in MODELS}
        for arm in ("b", "c", "d", "e"):
            ms = [res[key][f"{arm}{i}"] for i in range(1, 7) if res[key].get(f"{arm}{i}")]
            if ms:
                res[key][f"{arm.upper()} mean"] = {k: round(sum(x[k] for x in ms if x.get(k) is not None) / len(ms), 3)
                                                   for k in ms[0] if all(x.get(k) is not None for x in ms)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"summary_{split}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cols = ["correct", "silent", "visible", "all5_agree_pct", "auroc_agreement", "auroc_verdict", "verdict_approves_pct",
            "confidently_wrong_pct_of_silent", "auroc_checker", "checker_20pct_wrong", "checker_20pct_answered"]
    for key in res:
        print(f"\n{split}, {key} key")
        print("model    " + " ".join(f"{c[:9]:>9}" for c in cols))
        for m, v in res[key].items():
            if v:
                print(f"{m:8} " + " ".join(f"{str(v.get(c, '')):>9}" for c in cols))


if __name__ == "__main__":
    main()
