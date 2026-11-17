"""Live demo: ask a database a question, watch the agent work, and see whether the checker would answer.

    python scripts/demo.py            # then open http://localhost:8765 (needs Ollama with qwen3:8b running)

Nothing here changes the experiments: it runs the same agent (version 2), the same five attempts, the same
self-judgement and the same frozen abstention models as the report, on one question at a time.
- With a hint: the main abstention model (results/abstention_agent2.json).
- Without a hint, as a real user would ask: the model fitted without hints
  (results/abstention_agent2_nohint_nohint.json).
The decision uses each model's strictest frozen threshold ("answer about 20% of questions").
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlagent.agent import run  # noqa: E402
from sqlagent.db import DEV_DBS, ROOT, TEST_DBS, connect, execute, questions, schema_text  # noqa: E402
from sqlagent.oneshot import ask  # noqa: E402
from sqlagent.scoring import outcome, signature  # noqa: E402
from extract_features import describe  # noqa: E402
from fit_abstention import predict  # noqa: E402
from run_judge import judge  # noqa: E402

PORT = 8765
PAGE = ROOT / "demo" / "app.html"
MODELS = {True: json.loads((ROOT / "results" / "abstention_agent2.json").read_text()),
          False: json.loads((ROOT / "results" / "abstention_agent2_nohint_nohint.json").read_text())}
FEATURED = {1251}   # the question followed in the walkthrough: listed first
LOCK = threading.Lock()   # one question at a time: the GPU runs one model call at a time anyway


def databases() -> list[dict]:
    qs = questions()
    out = []
    for db in DEV_DBS + TEST_DBS:
        con = connect(db)
        tables = [r[0] for r in con.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%' order by name")]
        con.close()
        mine = sorted((q for q in qs if q["db_id"] == db), key=lambda q: q["question_id"] not in FEATURED)
        ex = [{"id": q["question_id"], "question": q["question"], "hint": q["evidence"] or "", "difficulty": q["difficulty"]}
              for q in mine][:8]
        out.append({"id": db, "half": "test" if db in TEST_DBS else "development", "tables": tables, "examples": ex})
    return out


def table_preview(res: dict, limit: int = 20) -> dict:
    if not res["ok"]:
        return {"ok": False, "error": res["error"][:300]}
    return {"ok": True, "columns": res["columns"], "rows": [[str(v) for v in r] for r in res["rows"][:limit]],
            "total": len(res["rows"])}


def answer(body: dict, send) -> None:
    db, text, hint_text = body["db"], body["question"].strip(), (body.get("hint") or "").strip()
    q = {"question_id": -1, "db_id": db, "question": text, "evidence": hint_text, "difficulty": ""}
    with_hint = bool(hint_text)

    send({"type": "phase", "text": "The agent is working (up to 6 steps)"})
    out = run(q, version=2, on_step=lambda e: send({"type": "step", **e}))
    steps = out["steps"]
    if not out["sql"]:
        send({"type": "final", "sql": "", "result": {"ok": False, "error": "The agent gave no final query."}})
        send({"type": "checker", "decision": "not sure", "reason": "No query to check.", "p": None})
        return
    res = execute(db, out["sql"])
    send({"type": "final", "sql": out["sql"], "result": table_preview(res), "steps": steps})

    if body.get("example"):
        ref = next((x for x in questions() if x["question_id"] == int(body["example"])), None)
        if ref and ref["db_id"] == db and ref["question"] == text:
            gold = execute(db, ref["SQL"], timeout=120)
            send({"type": "reference", "key": "original", "sql": ref["SQL"], "result": table_preview(gold),
                  "outcome": outcome(res, gold)})
            fixed = next((x for x in questions(fixed=True) if x["question_id"] == ref["question_id"]), None)
            if fixed and fixed["question"] == text and fixed["SQL"].strip() != ref["SQL"].strip():
                gold2 = execute(db, fixed["SQL"], timeout=120)
                send({"type": "reference", "key": "corrected", "sql": fixed["SQL"], "result": table_preview(gold2),
                      "outcome": outcome(res, gold2)})

    if not res["ok"]:
        send({"type": "checker", "decision": "not sure", "p": None,
              "reason": "The final query fails: this is a visible error, nothing to check."})
        return

    schema = schema_text(db)
    send({"type": "phase", "text": "Checking: one more answer at temperature 0"})
    one = ask(q, schema)
    send({"type": "phase", "text": "Checking: five independent attempts at temperature 0.7"})
    attempts = []
    for k in range(5):
        sql = ask(q, schema, temperature=0.7, seed=k + 1)
        attempts.append(signature(execute(db, sql)) if sql else "ERROR")
        send({"type": "attempt", "n": k + 1})
    send({"type": "phase", "text": "Checking: the model judges its own answer"})
    verdict = judge(q, out["sql"], schema)
    f = describe(q, out["sql"])
    sig = f["signature"]
    j = 0.0 if verdict is None else (1.0 if verdict["says_correct"] else -1.0)
    x = [sum(a == sig for a in attempts) / 5, len(set(attempts)), sum(a == "ERROR" for a in attempts) / 5,
         float((signature(execute(db, one)) if one else "ERROR") == sig), j, f["empty"], f["has_null"], f["has_duplicates"],
         f["single_value"], np.log1p(f["rows"]), f["columns"], f["joins"], f["distinct"], f["limit"], f["subqueries"],
         f["group_by"], np.log(max(f["length"], 1)), f["hint_terms_used"], steps,
         sum(t.get("ok") is False for t in out["trace"]), sum(t["action"] == "values" for t in out["trace"])]
    m = MODELS[with_hint]
    p = float(predict(m, np.array([x], dtype=float))[0])
    cut = m["dev_leave_one_database_out"]["at_cutoffs"]["answer_20pct"]
    send({"type": "checker", "p": round(p, 3), "threshold": round(cut["cutoff"], 3),
          "decision": "answer" if p >= cut["cutoff"] else "not sure",
          "model": "fitted with hints" if with_hint else "fitted without hints",
          "expected_wrong": cut["wrong_among_answered"],
          "clues": {"agreement": f"{sum(a == sig for a in attempts)} of 5 attempts return the same result",
                    "distinct": f"{len(set(attempts))} different result(s) among the attempts",
                    "one_shot": "the one-shot answer agrees" if x[3] else "the one-shot answer differs",
                    "judge": ("no verdict" if verdict is None else
                              f"the model says {'correct' if verdict['says_correct'] else 'wrong'} "
                              f"(confidence {verdict['confidence']:.0f})" + (f": {verdict['problem']}" if verdict["problem"] else "")),
                    "empty": "the result is empty" if f["empty"] else f"{f['rows']} row(s), {f['columns']} column(s)",
                    "steps": f"{steps} agent step(s), {int(x[19])} failed trial quer{'y' if x[19] == 1 else 'ies'}"}})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            data = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/databases":
            self._json(DBS)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/ask":
            return self._json({"error": "not found"}, 404)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if body.get("db") not in DEV_DBS + TEST_DBS or not (body.get("question") or "").strip():
            return self._json({"error": "choose a database and type a question"}, 400)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(event):
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()

        if not LOCK.acquire(blocking=False):
            send({"type": "error", "text": "Another question is being answered. Wait for it to finish."})
            return
        try:
            answer(body, send)
            send({"type": "done"})
        except Exception as e:   # shown in the page instead of a silent failure
            msg = str(e)
            if "refused" in msg.lower() or "Ollama" in msg:
                msg = "Ollama is not reachable: start Ollama, then ask again."
            send({"type": "error", "text": msg[:300]})
        finally:
            LOCK.release()


DBS = databases()

if __name__ == "__main__":
    print(f"Demo running: open http://localhost:{PORT} in your browser (Ctrl+C to stop).")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
