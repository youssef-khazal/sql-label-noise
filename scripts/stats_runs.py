"""Uncertainty with run-to-run variation included, and the analyses the audit asked for (docs/audit_2026-11.md,
B2-B4). No GPU. Writes results/stats_runs.json.

    python scripts/stats_runs.py

1. Two-level bootstrap: for each draw, resample the runs of each arm (with replacement), then the questions
   (with replacement); per-question rates are averaged over the drawn runs. 4,000 draws.
2. t-interval on database means (5 or 11 databases): a more conservative view of clustering.
3. Run ordering: the share of all ways to split the 2k runs into two groups of k that would make every B run
   above every C run (the smallest one-sided p-value k runs per arm can give: 1/20 for k = 3).
4. Same-text vs reworded questions: the corrected key rewords some questions (and the models re-answer them);
   on the others only the reference changes. C-B and the key gap are given on each part.
Main question set: test databases; second view: development and test together.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "harness" / "results"
sys.path.insert(0, str(ROOT / "harness" / "src"))
from sqlagent.db import questions  # noqa: E402

RNG = np.random.default_rng(1)
ARMS = {"A": ["a"], "B": ["b1", "b2", "b3"], "C": ["c1", "c2", "c3"], "D": ["d1", "d2", "d3"], "8B": [""], "OmniSQL": ["omnisql"]}
for k in (4, 5, 6):   # extra runs, if they exist (plan docs/extension2_plan.md)
    for a in ("b", "c", "e"):
        if (R / f"baseline_{a}{k}_fix_test.jsonl").exists():
            ARMS.setdefault(a.upper(), [])
for a in ("b", "c", "e"):
    runs = [f"{a}{k}" for k in range(1, 7) if (R / f"baseline_{a}{k}_fix_test.jsonl").exists()]
    if runs:
        ARMS[a.upper()] = runs


def w(s):
    return re.sub(r"\s+", " ", s or "").strip()


def reworded(split):
    o = {q["question_id"]: q for q in questions(split, fixed=False)}
    f = {q["question_id"]: q for q in questions(split, fixed=True)}
    return {i for i in o if w(o[i]["question"]) != w(f[i]["question"]) or w(o[i]["evidence"]) != w(f[i]["evidence"])}


def matrix(runs, key, splits):
    """questions (split, id) x runs x outcome -> 0/1; plus db per question."""
    per = []
    for r in runs:
        t = (f"_{r}" if r else "") + ("_fix" if key == "fixed" else "")
        d = {}
        for s in splits:
            for line in (R / f"baseline{t}_{s}.jsonl").read_text(encoding="utf-8").splitlines():
                x = json.loads(line)
                if x["outcome"] != "unscorable":
                    d[(s, x["question_id"])] = (x["db_id"], x["outcome"])
        per.append(d)
    qs = sorted(set.intersection(*(set(d) for d in per)))
    dbs = np.array([per[0][q][0] for q in qs])
    M = {o: np.array([[d[q][1] == o for d in per] for q in qs], dtype=float) for o in ("correct", "wrong", "error")}
    return qs, dbs, M


def two_level(Mx, My, idx=None, draws=4000):
    """difference y - x in points; resample runs then questions."""
    if idx is not None:
        Mx, My = Mx[idx], My[idx]
    n, kx, ky = len(Mx), Mx.shape[1], My.shape[1]
    est = 100 * (My.mean(1) - Mx.mean(1)).mean()
    out = []
    for _ in range(draws):
        rx, ry = RNG.integers(0, kx, kx), RNG.integers(0, ky, ky)
        q = RNG.integers(0, n, n)
        out.append(100 * (My[q][:, ry].mean(1) - Mx[q][:, rx].mean(1)).mean())
    return round(float(est), 1), [round(float(np.percentile(out, 2.5)), 1), round(float(np.percentile(out, 97.5)), 1)]


def t_db(Mx, My, dbs):
    from math import sqrt
    d = 100 * (My.mean(1) - Mx.mean(1))
    m = np.array([d[dbs == db].mean() for db in np.unique(dbs)])
    k = len(m)
    tq = {4: 2.776, 5: 2.776, 10: 2.228, 11: 2.228}.get(k, 2.0)   # t quantile, k-1 degrees of freedom
    t = {5: 2.776, 11: 2.228}.get(k, tq)
    se = m.std(ddof=1) / sqrt(k)
    lower, tie, higher = int((np.round(m, 6) < 0).sum()), int((np.round(m, 6) == 0).sum()), int((np.round(m, 6) > 0).sum())
    return [round(float(m.mean() - t * se), 1), round(float(m.mean() + t * se), 1)], {"lower": lower, "tied": tie, "higher": higher}


def ordering_p(Mx, My, o):
    """one-sided: share of relabellings of the runs giving an ordering at least as extreme as 'all y below all x'."""
    tot = list(Mx[:, :].sum(0)) + list(My[:, :].sum(0))
    k = Mx.shape[1]
    obs_all = max(tot[k:]) < min(tot[:k])
    combos = list(itertools.combinations(range(len(tot)), k))
    extreme = sum(max(tot[j] for j in range(len(tot)) if j not in c) < min(tot[i] for i in c) for c in combos)
    return {"x_runs": [int(v) for v in tot[:k]], "y_runs": [int(v) for v in tot[k:]], "all_y_below_all_x": bool(obs_all),
            "one_sided_p": round(extreme / len(combos), 4) if obs_all else None}


def main():
    out = {}
    for splits in (["test"], ["dev", "test"]):
        name = "+".join(splits)
        rw = set().union(*[{(s, q) for q in reworded(s)} for s in splits])
        res = {}
        for y, x in (("C", "B"), ("D", "C"), ("D", "B"), ("C", "A"), ("C", "8B"), ("E", "B"), ("C", "E")):
            if x not in ARMS or y not in ARMS:
                continue
            for key in ("fixed", "original"):
                qs, dbs, MX = matrix(ARMS[x], key, splits)
                qs2, _, MY = matrix(ARMS[y], key, splits)
                assert qs == qs2
                same = np.array([q not in rw for q in qs])
                r = {"questions": len(qs), "runs": [len(ARMS[y]), len(ARMS[x])]}
                for o, lab in (("correct", "correct"), ("wrong", "silent"), ("error", "visible")):
                    est, ci2 = two_level(MX[o], MY[o])
                    tci, counts = t_db(MX[o], MY[o], dbs)
                    r[lab] = {"difference": est, "ci_runs_and_questions": ci2, "t_interval_database_means": tci,
                              "databases": counts,
                              "same_text": two_level(MX[o], MY[o], np.where(same)[0]),
                              "reworded": two_level(MX[o], MY[o], np.where(~same)[0]), "n_same_text": int(same.sum())}
                    if MX[o].shape[1] == MY[o].shape[1] > 1:
                        r[lab]["run_ordering"] = ordering_p(MX[o], MY[o], o) if lab == "silent" else None
                res[f"{y} minus {x}, {key} key"] = r
        # key gap: B's (original - corrected) minus C's, overall / same text / reworded
        if "B" in ARMS and "C" in ARMS:
            qs, dbs, BO = matrix(ARMS["B"], "original", splits)
            _, _, BF = matrix(ARMS["B"], "fixed", splits)
            _, _, CO = matrix(ARMS["C"], "original", splits)
            _, _, CF = matrix(ARMS["C"], "fixed", splits)
            same = np.array([q not in rw for q in qs])
            gx = BO["correct"] - BF["correct"]           # per question per run (runs aligned by index)
            gy = CO["correct"] - CF["correct"]
            res["key gap, B minus C"] = {"all": two_level(gy, gx), "same_text": two_level(gy, gx, np.where(same)[0]),
                                         "reworded": two_level(gy, gx, np.where(~same)[0]),
                                         "t_interval_database_means": t_db(gy, gx, dbs)[0], "n_same_text": int(same.sum()),
                                         "n_reworded": int((~same).sum())}
        out[name] = res
    (ROOT / "results" / "stats_runs.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, res in out.items():
        print("\n==", name)
        for k, v in res.items():
            if "silent" in v:
                s = v["silent"]
                print(f"{k}: silent {s['difference']} runs+q {s['ci_runs_and_questions']} t-db {s['t_interval_database_means']} dbs {s['databases']} same {s['same_text']} reworded {s['reworded']} order {s.get('run_ordering')}")
                c = v["correct"]
                print(f"   correct {c['difference']} runs+q {c['ci_runs_and_questions']} same {c['same_text']} reworded {c['reworded']}")
            else:
                print(k, v)


if __name__ == "__main__":
    main()
