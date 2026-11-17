"""Step 12: the analyses requested by the independent audit (docs/audit_2026-11.md), no GPU.

    python scripts/audit_analyses.py

1. Accuracy on all 497 scorable questions (both halves), for comparison with published Mini-Dev figures.
2. The main abstention model: development (leave one database out) against test, per-database breakdown of
   the answers kept, and an interval that resamples whole databases.
3. Simpler checkers: "all five attempts agree and the model approves", a two-signal model (agreement and
   verdict), and the model without the five attempts.
4. What the silent errors are: extra columns, column order, rounding only, missing column, other.
5. Reasoning mode on the questions whose text is identical in both answer keys.
Writes results/audit_analyses.json.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlagent.db import ROOT, execute, questions  # noqa: E402
from fit_abstention import auroc, fit, predict, table  # noqa: E402
from test_summary import ci, load  # noqa: E402

rng = np.random.default_rng(0)
OUT = ROOT / "results" / "audit_analyses.json"
out: dict = json.loads(OUT.read_text()) if OUT.exists() else {}


def scorable(name):
    return {q: r for q, r in load(name).items() if r["outcome"] != "unscorable"}


def part1() -> None:
    # 1. pooled accuracy
    pooled = {}
    for s in ("baseline", "agent2", "baseline_think", "agent2_think"):
        o = [r["outcome"] for sp in ("dev", "test") for r in scorable(f"{s}_{sp}.jsonl").values()]
        pooled[s] = {"questions": len(o), "correct": round(o.count("correct") / len(o), 3)}
    v = json.loads((ROOT / "results" / "voting_think.json").read_text())
    n = v["dev"]["questions"] + v["test"]["questions"]
    pooled["reasoning_vote"] = {"questions": n, "correct": round((v["dev"]["vote"]["correct"]["share"] * v["dev"]["questions"]
                                                                 + v["test"]["vote"]["correct"]["share"] * v["test"]["questions"]) / n, 3)}
    out["pooled_accuracy"] = pooled


def part2() -> None:
    # 2. main abstention model, dev vs test, per database, database-level interval
    m = json.loads((ROOT / "results" / "abstention_agent2.json").read_text())
    cut = m["dev_leave_one_database_out"]["at_cutoffs"]["answer_20pct"]["cutoff"]
    X, y, dbs, _ = table("test", "agent2")
    p = predict(m, X)
    keep = p >= cut
    per_db = {d: {"kept": int(keep[dbs == d].sum()), "wrong": int((1 - y[keep & (dbs == d)]).sum())} for d in np.unique(dbs)}
    boot = []
    for _ in range(2000):
        pick = rng.choice(np.unique(dbs), len(np.unique(dbs)))
        idx = np.concatenate([np.where(dbs == d)[0] for d in pick])
        k = keep[idx]
        if k.sum():
            boot.append(float((1 - y[idx][k]).mean()))
    out["main_checker"] = {"development_loo": m["dev_leave_one_database_out"]["at_cutoffs"]["answer_20pct"],
                           "development_auroc": m["dev_leave_one_database_out"]["auroc"],
                           "test": {"kept": int(keep.sum()), "wrong": int((1 - y[keep]).sum()), "auroc": round(auroc(p, y), 3)},
                           "test_by_database": per_db,
                           "wrong_among_kept_ci95_resampling_databases": [round(float(np.quantile(boot, q)), 3) for q in (0.025, 0.975)]}


def part3() -> None:
    # 3. simpler checkers (fitted on development answers, applied to test)
    m = json.loads((ROOT / "results" / "abstention_agent2.json").read_text())
    X, y, _, _ = table("test", "agent2")
    p = predict(m, X)
    keep = p >= m["dev_leave_one_database_out"]["at_cutoffs"]["answer_20pct"]["cutoff"]
    Xd, yd, _, _ = table("dev", "agent2")
    rule = (X[:, 0] == 1.0) & (X[:, 4] == 1.0)
    simple = {"rule_all_agree_and_approved": {"kept": int(rule.sum()), "wrong": int((1 - y[rule]).sum())}}
    for name, cols in (("two_signals_agreement_and_verdict", [0, 4]), ("without_the_five_attempts", [i for i in range(21) if i not in (0, 1, 2)])):
        mm = fit(Xd[:, cols], yd)
        pp = predict(mm, X[:, cols])
        top = np.argsort(-pp)[:int(keep.sum())]
        simple[name] = {"auroc": round(auroc(pp, y), 3), "wrong_in_top_kept": int((1 - y[top]).sum()), "kept": int(keep.sum())}
    full_top = np.argsort(-p)[:int(keep.sum())]
    simple["full_model"] = {"auroc": round(auroc(p, y), 3), "wrong_in_top_kept": int((1 - y[full_top]).sum()), "kept": int(keep.sum())}
    out["simpler_checkers"] = simple


def part4() -> None:
    # 4. what the silent errors are
    def kind(pred_rows, gold_rows):
        P, G = [tuple(r) for r in pred_rows], [tuple(r) for r in gold_rows]
        if not P or not G:
            return "other"
        np_, ng = len(P[0]), len(G[0])
        if len(P) == len(G) and np_ == ng and sorted(map(sorted, map(lambda r: map(str, r), P))) == sorted(map(sorted, map(lambda r: map(str, r), G))):
            return "column_order"
        def proj(rows, idx):
            return set(tuple(r[i] for i in idx) for r in rows)
        if np_ > ng and any(proj(P, idx) == set(G) for idx in itertools.permutations(range(np_), ng)):
            return "extra_columns"
        if ng > np_ and any(proj(G, idx) == set(P) for idx in itertools.permutations(range(ng), np_)):
            return "missing_column"
        def rnd(rows):
            return set(tuple(round(v, 2) if isinstance(v, float) else (float(v) if isinstance(v, int) else v) for v in r) for r in rows)
        if np_ == ng and len(P) == len(G) and rnd(P) == rnd(G):
            return "rounding_only"
        return "other"


    shapes = {}
    qs = {q["question_id"]: q for q in questions("test")}
    cache_p = ROOT / "results" / "audit_shapes_cache.json"   # resumable: re-running the queries is slow
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    for s in ("baseline", "agent2"):
        counts: dict = {}
        for qid, r in scorable(f"{s}_test.jsonl").items():
            if r["outcome"] != "wrong":
                continue
            ck = f"{s}:{qid}"
            if ck in cache:
                counts[cache[ck]] = counts.get(cache[ck], 0) + 1
                continue
            g = execute(qs[qid]["db_id"], qs[qid]["SQL"], timeout=10)
            a = execute(qs[qid]["db_id"], r["sql"], timeout=10)
            small = a["ok"] and g["ok"] and a["rows"] and g["rows"] and len(a["rows"]) <= 2000 and max(len(a["rows"][0]), len(g["rows"][0])) <= 5
            k = kind(a["rows"], g["rows"]) if small else "other"
            counts[k] = counts.get(k, 0) + 1
            cache[ck] = k
            cache_p.write_text(json.dumps(cache), encoding="utf-8")
        shapes[s] = counts
    out["silent_error_shapes_test"] = shapes


def part5() -> None:
    # 5. reasoning on questions with identical text in both answer keys
    orig = {q["question_id"]: q for q in questions(fixed=False)}
    fixd = {q["question_id"]: q for q in questions(fixed=True)}
    w = lambda t: " ".join((t or "").split())   # same rule as prepare_fixed.py
    same = {i for i in orig if w(orig[i]["question"]) == w(fixd[i]["question"]) and w(orig[i]["evidence"]) == w(fixd[i]["evidence"])}
    ident = {}
    for sp in ("dev", "test"):
        for key, suf in (("original", ""), ("corrected", "_fix")):
            a, b = scorable(f"baseline{suf}_{sp}.jsonl"), scorable(f"baseline_think{suf}_{sp}.jsonl")
            c = [q for q in a if q in b and q in same]
            d = [(b[q]["outcome"] == "wrong") - (a[q]["outcome"] == "wrong") for q in c]
            ident[f"{sp}_{key}"] = {"questions": len(c), "change_in_silent_errors": round(float(np.mean(d)), 3), "ci95": ci(d, rng)}
    out["reasoning_on_identical_text"] = ident


if __name__ == "__main__":
    for n in sys.argv[1:] or ["1", "2", "3", "4", "5"]:   # e.g. python scripts/audit_analyses.py 4 (long parts can be run alone)
        globals()["part" + n]()
        OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
