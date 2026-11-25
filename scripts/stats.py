"""Uncertainty of the main comparisons (plan section 5.1), no GPU.

    python scripts/stats.py
For each comparison and answer key: the difference in correct / silent / visible rates (percentage
points), from per-question rates averaged over the three seeds of each arm (A and the 8B have one run);
95% intervals by bootstrap over questions and by bootstrap over whole databases (questions of one database
are not independent; the test half has only 5 databases, so that interval is rough); the number of the 9
B-seed / C-seed pairs whose difference has the same sign; the difference database by database.
Main: test databases. Also reported: development and test together (11 databases, 497 questions); no
choice about B or C was made on the development databases, so they are fair evidence for B vs C.
Writes results/stats.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "harness" / "results"
RNG = np.random.default_rng(0)
B_RUNS, C_RUNS = ["b1", "b2", "b3"], ["c1", "c2", "c3"]


def load(run: str, key: str, split: str) -> dict:
    """question_id -> (db_id, outcome); run '' is the 8B of the previous project."""
    t = (f"_{run}" if run else "") + ("_fix" if key == "fixed" else "")
    out = {}
    for line in (R / f"baseline{t}_{split}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["outcome"] != "unscorable":
            out[r["question_id"]] = (r["db_id"], r["outcome"])
    return out


def rates(runs, key, splits):
    """Per question, the share of runs with each outcome; plus the db of each question."""
    data = {s: [load(r, key, s) for r in runs] for s in splits}
    qids, dbs, mat = [], [], {o: [] for o in ("correct", "wrong", "error")}
    for s in splits:
        common = set.intersection(*(set(d) for d in data[s]))
        for q in sorted(common):
            qids.append((s, q))
            dbs.append(data[s][0][q][0])
            for o in mat:
                mat[o].append(np.mean([d[q][1] == o for d in data[s]]))
    return qids, np.array(dbs), {o: np.array(v) for o, v in mat.items()}


def compare(x_runs, y_runs, key, splits, label):
    qx, dbs, X = rates(x_runs, key, splits)
    qy, _, Y = rates(y_runs, key, splits)
    assert qx == qy, "question sets differ"
    n = len(qx)
    u_dbs = np.unique(dbs)
    res = {"label": label, "key": key, "splits": splits, "questions": n, "databases": len(u_dbs)}
    for o, name in (("correct", "correct"), ("wrong", "silent"), ("error", "visible")):
        d = 100 * (Y[o] - X[o])   # y minus x, percentage points
        est = d.mean()
        bq = [d[RNG.integers(0, n, n)].mean() for _ in range(4000)]
        by_db = {db: d[dbs == db].mean() for db in u_dbs}
        bd = []
        for _ in range(4000):
            pick = RNG.choice(u_dbs, len(u_dbs))
            idx = np.concatenate([np.where(dbs == db)[0] for db in pick])
            bd.append(d[idx].mean())
        res[name] = {"difference": round(float(est), 1),
                     "ci_questions": [round(float(np.percentile(bq, 2.5)), 1), round(float(np.percentile(bq, 97.5)), 1)],
                     "ci_databases": [round(float(np.percentile(bd, 2.5)), 1), round(float(np.percentile(bd, 97.5)), 1)],
                     "by_database": {db: round(float(v), 1) for db, v in by_db.items()},
                     # rounded first: an exact tie computed in floating point (e.g. -0.0000001) is a tie, not agreement
                     "databases_same_sign": int(sum(np.sign(round(float(v), 6)) == np.sign(round(float(est), 6)) and round(float(v), 6) != 0 for v in by_db.values())),
                     "databases_tied": int(sum(round(float(v), 6) == 0 for v in by_db.values()))}
        if len(x_runs) == 3 and len(y_runs) == 3:
            pair = []
            for xr in x_runs:
                for yr in y_runs:
                    _, _, Xi = rates([xr], key, splits)
                    _, _, Yi = rates([yr], key, splits)
                    pair.append(100 * (Yi[o] - Xi[o]).mean())
            res[name]["seed_pairs_same_sign"] = int(sum(np.sign(round(p, 6)) == np.sign(round(float(est), 6)) and round(p, 6) != 0 for p in pair))
            res[name]["seed_pairs_range"] = [round(float(min(pair)), 1), round(float(max(pair)), 1)]
    return res


def key_gap(runs, splits):
    """(accuracy on the original key) minus (accuracy on the corrected key), per question, for the alignment test."""
    q1, dbs, O = rates(runs, "original", splits)
    q2, _, F = rates(runs, "fixed", splits)
    common = [i for i, q in enumerate(q1) if q in set(q2)]
    idx2 = {q: i for i, q in enumerate(q2)}
    return [q1[i] for i in common], dbs[common], 100 * (O["correct"][common] - F["correct"][[idx2[q1[i]] for i in common]])


def gap_compare(splits):
    qb, dbs, gb = key_gap(B_RUNS, splits)
    qc, _, gc = key_gap(C_RUNS, splits)
    assert qb == qc
    d = gb - gc
    n, u = len(d), np.unique(dbs)
    bq = [d[RNG.integers(0, n, n)].mean() for _ in range(4000)]
    bd = [np.concatenate([d[dbs == db] for db in RNG.choice(u, len(u))]).mean() for _ in range(4000)]
    return {"label": "key alignment: B's gap minus C's gap (gap = original-key minus corrected-key accuracy)",
            "splits": splits, "questions": n, "B_gap": round(float(gb.mean()), 1), "C_gap": round(float(gc.mean()), 1),
            "difference": round(float(d.mean()), 1),
            "ci_questions": [round(float(np.percentile(bq, 2.5)), 1), round(float(np.percentile(bq, 97.5)), 1)],
            "ci_databases": [round(float(np.percentile(bd, 2.5)), 1), round(float(np.percentile(bd, 97.5)), 1)],
            "by_database": {db: round(float(d[dbs == db].mean()), 1) for db in u}}


def main() -> None:
    out = []
    for splits in (["test"], ["dev", "test"]):
        for key in ("fixed", "original"):
            out.append(compare(B_RUNS, C_RUNS, key, splits, "C minus B"))
            out.append(compare(["a"], B_RUNS, key, splits, "B minus A"))
            out.append(compare(["a"], C_RUNS, key, splits, "C minus A"))
            out.append(compare([""], C_RUNS, key, splits, "C minus 8B"))
            out.append(compare([""], B_RUNS, key, splits, "B minus 8B"))
        out.append(gap_compare(splits))
    # D with its three runs (D2 and D3 added after D1's results, docs/runs.md 23 Nov)
    D_RUNS = ["d1", "d2", "d3"]
    for key in ("fixed", "original"):
        out.append(compare(B_RUNS, D_RUNS, key, ["test"], "D(3 runs) minus B"))
        out.append(compare(C_RUNS, D_RUNS, key, ["test"], "D(3 runs) minus C"))
    # extension (docs/extension_plan.md): one run each, so no seed pairs
    for key in ("fixed", "original"):
        out.append(compare(B_RUNS, ["d1"], key, ["test"], "D minus B"))
        out.append(compare(C_RUNS, ["d1"], key, ["test"], "D minus C"))
        out.append(compare(C_RUNS, ["omnisql"], key, ["test"], "OmniSQL minus C"))
    (ROOT / "results" / "stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out:
        if "correct" in r:
            print(f"\n{r['label']:11} {r['key']:8} {'+'.join(r['splits']):8} n={r['questions']}")
            for m in ("correct", "silent", "visible"):
                v = r[m]
                extra = f" seeds {v['seed_pairs_same_sign']}/9 {v['seed_pairs_range']}" if "seed_pairs_same_sign" in v else ""
                print(f"   {m:8} {v['difference']:+6.1f}  q-CI {v['ci_questions']}  db-CI {v['ci_databases']}  dbs same sign {v['databases_same_sign']}/{r['databases']}{extra}")
        else:
            print(f"\n{r['label']} {'+'.join(r['splits'])}: B {r['B_gap']} C {r['C_gap']} diff {r['difference']} q-CI {r['ci_questions']} db-CI {r['ci_databases']} {r['by_database']}")


if __name__ == "__main__":
    main()
