"""The agent: a loop in which the model looks at the database before it commits to an answer.

At each step the model returns one JSON action:
  {"action": "query",  "sql": "..."}                      run a query and see the first rows (or the error)
  {"action": "values", "table": "...", "column": "...", "contains": "..."}   look up real values of a column
  {"action": "answer", "sql": "..."}                      the final query
The loop stops at "answer" or after MAX_STEPS. Everything the agent did is kept in a trace, which is what
the confidence signals of step 3 are computed from.
"""

from __future__ import annotations

import json

from .db import execute, schema_text
from .llm import chat, hint

MAX_STEPS = 6
SYSTEM = """You answer questions about a SQLite database by writing one final SQL query.
Work in small steps. At each step reply with ONE JSON object and nothing else:
  {{"action": "query", "sql": "<SQLite query>"}}  to run a query and see its first rows or its error
  {{"action": "values", "table": "<table>", "column": "<column>", "contains": "<text>"}}  to see real values of a column
  {{"action": "answer", "sql": "<SQLite query>"}}  when you are sure: the final query
Rules: check how values are really written before filtering on them; if a query fails or returns nothing,
find out why and fix it; the final query returns only the columns the question asks for.
You have at most {max_steps} steps.

Database:
{schema}"""


# Version 2: what the first run on the development databases showed. The hint's spelling of a value is
# sometimes not the one in the data; the model sometimes answers with numbers it copied from an earlier
# result; it often returns more columns than asked. The first two are also enforced in code below.
SYSTEM_V2_EXTRA = """
Before your answer, make sure that:
- every text value you filter on is written exactly as in the data (use "values"; the hint can misspell it);
- the final query computes the answer from the tables (never type in numbers you saw in a result);
- it returns exactly what is asked: no extra columns, DISTINCT when the question asks for a list of things."""


def _show(res: dict, limit: int = 5, width: int = 700) -> str:
    if not res["ok"]:
        return "ERROR: " + res["error"][:300]
    n = len(res["rows"])
    head = "; ".join(str(r) for r in res["rows"][:limit])
    more = f" ... ({n}{'+' if res.get('truncated') else ''} rows in total)" if n > limit else f" ({n} rows)"
    return ("columns " + str(res["columns"]) + ": " + head)[:width] + more


def _values(db_id: str, table: str, column: str, contains: str) -> str:
    t, c = table.replace('"', ""), column.replace('"', "")
    like = (contains or "").replace("'", "''")
    res = execute(db_id, f'select distinct "{c}" from "{t}" where cast("{c}" as text) like \'%{like}%\' limit 12', timeout=15)
    return _show(res, limit=12)


def run(question: dict, ask=chat, version: int = 1, on_step=None) -> dict:
    """Answer one benchmark question. Returns {"sql", "steps", "trace"}; sql is "" if the agent gave none.
    on_step, if given, is called after every step with what the agent did and saw (used by the demo only)."""
    show = on_step or (lambda event: None)
    db = question["db_id"]
    system = SYSTEM.format(max_steps=MAX_STEPS, schema=schema_text(db)) + (SYSTEM_V2_EXTRA if version >= 2 else "")
    objections = set()   # version 2: each objection to a final answer is raised once
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Question: {question['question']}\nHint: {hint(question)}"}]
    trace, last_ok = [], ""
    for step in range(MAX_STEPS):
        raw = ask(msgs)
        try:
            act = json.loads(raw)
            kind = act.get("action")
        except (json.JSONDecodeError, AttributeError):
            act, kind = {}, None
        if kind == "answer" and act.get("sql"):
            sql = str(act["sql"]).strip()
            objection = None
            if version >= 2 and step < MAX_STEPS - 1:
                res = execute(db, sql, timeout=20)
                if "from" not in sql.lower().split():
                    objection = "constants"
                elif not res["ok"]:
                    objection = "fails"
                elif not res["rows"]:
                    objection = "empty"
            if objection is None or objection in objections:
                trace.append({"action": "answer"})
                show({"action": "answer", "sql": sql})
                return {"sql": sql, "steps": step + 1, "trace": trace}
            objections.add(objection)
            obs = {"constants": "REFUSED: the final query must compute the answer from the tables, not restate numbers.",
                   "fails": "REFUSED: this query fails: " + res.get("error", "")[:200],
                   "empty": "WARNING: this query returns no rows. Check that the values you filter on are written "
                            "exactly as in the data. If no rows is really the answer, give the same answer again."}[objection]
            trace.append({"action": "objection", "kind": objection})
            show({"action": "objection", "sql": sql, "observation": obs})
            left = MAX_STEPS - step - 1
            msgs += [{"role": "assistant", "content": raw[:1500]},
                     {"role": "user", "content": f"Result: {obs}\n({left} step{'s' if left != 1 else ''} left)"}]
            continue
        if kind == "query" and act.get("sql"):
            res = execute(db, str(act["sql"]), timeout=20)
            obs = _show(res)
            if res["ok"] and res["rows"]:
                last_ok = str(act["sql"]).strip()
            trace.append({"action": "query", "ok": res["ok"], "rows": len(res["rows"]) if res["ok"] else None})
            show({"action": "query", "sql": str(act["sql"]), "observation": obs})
        elif kind == "values" and act.get("table") and act.get("column"):
            obs = _values(db, str(act["table"]), str(act["column"]), str(act.get("contains", "")))
            trace.append({"action": "values", "ok": not obs.startswith("ERROR")})
            show({"action": "values", "table": str(act["table"]), "column": str(act["column"]), "contains": str(act.get("contains", "")), "observation": obs})
        else:
            obs = 'ERROR: reply with one JSON object whose "action" is "query", "values" or "answer".'
            trace.append({"action": "invalid"})
            show({"action": "invalid", "observation": obs})
        left = MAX_STEPS - step - 1
        msgs += [{"role": "assistant", "content": raw[:1500]},
                 {"role": "user", "content": f"Result: {obs}\n({left} step{'s' if left != 1 else ''} left"
                                             + ("; give your answer now)" if left == 1 else ")")}]
    # out of steps: fall back on the last query that returned something
    trace.append({"action": "fallback"})
    show({"action": "fallback", "sql": last_ok})
    return {"sql": last_ok, "steps": MAX_STEPS, "trace": trace}
