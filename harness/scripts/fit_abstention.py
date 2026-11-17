"""Step 3: learn when to answer and when to say "I am not sure".

    python scripts/fit_abstention.py --source agent2            # fit on the development databases
    python scripts/fit_abstention.py --source agent2 --apply    # frozen model on the test databases
    python scripts/fit_abstention.py --source agent2_think --model agent2 --apply   # same frozen model, other answers

A small logistic regression gives each answer a probability of being right, from the features of
extract_features.py. On the development side it is judged honestly by leaving one database out at a
time (the model never sees the database it is scored on). The cut-offs for answering 20%, 30%, 40% and
50% of the questions are chosen there and saved with the model in results/abstention_<source>.json;
--apply uses them unchanged on the test databases.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.llm import TAG  # noqa: E402
from sqlagent.db import ROOT, questions  # noqa: E402

FEATURES = ["agreement", "attempts_distinct", "attempts_failed", "other_agrees", "judge", "empty", "has_null",
            "has_duplicates", "single_value", "log_rows", "columns", "joins", "distinct", "limit", "subqueries",
            "group_by", "log_length", "hint_terms_used", "steps", "failed_queries", "value_lookups"]
COVERAGES = [0.2, 0.3, 0.4, 0.5]


def table(split: str, source: str):
    feats = json.loads((ROOT / "results" / f"features{TAG}_{split}.json").read_text())
    rows = [f for f in feats.values() if f["source"] == source]
    other = "baseline" + TAG if source != "baseline" + TAG else "agent"   # the one-shot answer of the same setup
    sig = {f["question_id"]: f["signature"] for f in feats.values() if f["source"] == other}
    X = []
    for f in rows:
        j = f["judge_says_correct"]
        X.append([f["agreement"], f["attempts_distinct"], f["attempts_failed"], float(sig.get(f["question_id"]) == f["signature"]),
                  0.0 if j is None else (1.0 if j else -1.0), f["empty"], f["has_null"], f["has_duplicates"], f["single_value"],
                  np.log1p(f["rows"]), f["columns"], f["joins"], f["distinct"], f["limit"], f["subqueries"], f["group_by"],
                  np.log(max(f["length"], 1)), f["hint_terms_used"], f.get("steps", 0), f.get("failed_queries", 0),
                  f.get("value_lookups", 0)])
    return (np.array(X, dtype=float), np.array([f["right"] for f in rows], dtype=float),
            np.array([f["db_id"] for f in rows]), len(questions(split)))


def fit(X, y, l2: float = 3.0, iters: int = 50):
    """Logistic regression with an L2 penalty, by Newton's method, on standardized features."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    pen = np.r_[0.0, np.full(Z.shape[1] - 1, l2)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + pen * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen)
        w = w - np.linalg.solve(H, g)
    return {"mean": mu.tolist(), "sd": sd.tolist(), "weights": w.tolist()}


def predict(m, X):
    Z = np.c_[np.ones(len(X)), (X - np.array(m["mean"])) / np.array(m["sd"])]
    return 1 / (1 + np.exp(-Z @ np.array(m["weights"])))


def auroc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def at_cutoffs(p, y, total, cutoffs):
    out = {}
    for name, c in cutoffs.items():
        keep = p >= c
        out[name] = {"cutoff": round(float(c), 4), "answered": round(float(keep.sum() / total), 3),
                     "wrong_among_answered": round(float(1 - y[keep].mean()), 3) if keep.any() else None, "n": int(keep.sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="agent2")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--model", default=None, help="with --apply: use the frozen model of another source (default: its own)")
    a = ap.parse_args()
    path = ROOT / "results" / f"abstention_{a.source}{TAG}.json"
    if a.apply:
        m = json.loads((ROOT / "results" / (f"abstention_{a.model}.json" if a.model else path.name)).read_text())
        X, y, _, total = table("test", a.source)
        p = predict(m, X)
        res = {"source": a.source, "model_fitted_on": a.model or a.source, "split": "test", "questions": total, "answers_that_ran": len(y),
               "wrong_among_all_that_ran": round(float(1 - y.mean()), 3), "auroc": round(auroc(p, y), 3),
               "at_frozen_cutoffs": at_cutoffs(p, y, total, {k: v["cutoff"] for k, v in m["dev_leave_one_database_out"]["at_cutoffs"].items()})}
        (ROOT / "results" / (path.stem + (f"_with_{a.model}" if a.model else "") + "_test.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))
        return
    X, y, dbs, total = table("dev", a.source)
    p = np.zeros(len(y))
    for db in np.unique(dbs):
        te = dbs == db
        p[te] = predict(fit(X[~te], y[~te]), X[te])
    order = np.sort(p)[::-1]
    cutoffs = {f"answer_{int(c * 100)}pct": order[min(int(round(c * total)), len(order)) - 1] for c in COVERAGES}
    m = fit(X, y)
    m.update({"source": a.source, "features": FEATURES,
              "dev_leave_one_database_out": {"questions": total, "answers_that_ran": len(y),
                                             "wrong_among_all_that_ran": round(float(1 - y.mean()), 3),
                                             "auroc": round(auroc(p, y), 3), "at_cutoffs": at_cutoffs(p, y, total, cutoffs)},
              "standardized_weights": {f: round(w, 3) for f, w in sorted(zip(FEATURES, m["weights"][1:]), key=lambda t: -abs(t[1]))}})
    path.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps({k: m[k] for k in ("source", "dev_leave_one_database_out", "standardized_weights")}, indent=1))


if __name__ == "__main__":
    main()
