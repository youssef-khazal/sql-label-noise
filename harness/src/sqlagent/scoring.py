"""Execution accuracy: an answer is right when its result equals the result of the reference query.

BIRD's official rule compares the two results as sets of rows (order and duplicates ignored). We keep it
as the headline measure so numbers are comparable with published ones, and add a stricter check that
also requires the same number of rows, to see how much the lenient rule hides.
"""

from __future__ import annotations

import hashlib
from collections import Counter


def _norm(rows):
    return [tuple(round(x, 6) if isinstance(x, float) else x for x in r) for r in rows]


def same_result(pred_rows, gold_rows) -> bool:
    """BIRD's rule: equal as sets of rows."""
    return set(_norm(pred_rows)) == set(_norm(gold_rows))


def same_result_strict(pred_rows, gold_rows) -> bool:
    """Equal as multisets of rows (same rows, same counts; order still ignored)."""
    return Counter(_norm(pred_rows)) == Counter(_norm(gold_rows))


def outcome(pred: dict | None, gold: dict) -> str:
    """One of: correct, wrong (ran and returned something else: the silent error), error (did not run),
    no_answer (the agent declined), unscorable (the reference query itself did not run)."""
    if not gold["ok"]:
        return "unscorable"
    if pred is None:
        return "no_answer"
    if not pred["ok"]:
        return "error"
    return "correct" if same_result(pred["rows"], gold["rows"]) else "wrong"


def signature(res: dict | None) -> str:
    """A short fingerprint of a result, to tell whether two queries returned the same thing."""
    if res is None or not res["ok"]:
        return "ERROR"
    rows = sorted(repr(r) for r in set(_norm(res["rows"])))
    return hashlib.md5("\n".join(rows).encode()).hexdigest()[:12]
