"""The one-shot prompt of the previous project, copied unchanged so that training and evaluation see
exactly the same input.

Source: sql-agent-reliability, commit 5740794113d30e98d8e0af6550ad0f90d485a000 (16 Nov 2026),
src/sqlagent/oneshot.py (PROMPT) and src/sqlagent/db.py (schema_text, without the data dictionary,
which the main runs did not use). Only the database location differs: BIRD Train instead of Mini-Dev.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DBS = ROOT / "data" / "raw" / "train" / "train_databases"

PROMPT = """You write SQLite queries. Here is the database:

{schema}

Question: {question}
Hint: {evidence}

Write one SQLite query that answers the question. Return only the columns the question asks for.
Answer with JSON only: {{"sql": "<query>"}}"""


def connect(db_id: str) -> sqlite3.Connection:
    """Read-only connection to a BIRD Train database."""
    path = TRAIN_DBS / db_id / f"{db_id}.sqlite"
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def schema_text(db_id: str, samples: int = 3) -> str:
    """Same text as sql-agent-reliability's db.schema_text with the data dictionary off."""
    con = connect(db_id)
    out = []
    tables = [r[0] for r in con.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%' order by name")]
    for t in tables:
        cols = con.execute(f'pragma table_info("{t}")').fetchall()
        fks = {r[3]: (r[2], r[4]) for r in con.execute(f'pragma foreign_key_list("{t}")')}
        lines = []
        for _, name, typ, _, _, pk in cols:
            ex = [r[0] for r in con.execute(f'select distinct "{name}" from "{t}" where "{name}" is not null limit {samples}')]
            ex = ", ".join(repr(x)[:40] for x in ex)
            extra = " primary key" if pk else ""
            if name in fks:
                extra += f' references "{fks[name][0]}"("{fks[name][1]}")'
            lines.append(f'  "{name}" {typ or "TEXT"}{extra},  -- ' + f"e.g. {ex}")
        out.append(f'CREATE TABLE "{t}" (\n' + "\n".join(lines) + "\n);")
    con.close()
    return "\n\n".join(out)


def user_message(schema: str, question: str, evidence: str | None) -> str:
    return PROMPT.format(schema=schema, question=question, evidence=evidence or "none")


def strip_comments(sql: str) -> str:
    """Remove -- line comments and /* */ block comments that are outside quotes. Needed before joining
    a query onto one line: otherwise everything after a -- would silently become part of the comment."""
    out, i, quote = [], 0, None
    while i < len(sql):
        ch = sql[i]
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            i += 1
        elif ch in "'\"`":
            quote = ch
            out.append(ch)
            i += 1
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            i = len(sql) if j < 0 else j
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            out.append(" ")
            i = len(sql) if j < 0 else j + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def one_line(sql: str) -> str:
    """Remove comments, join the query onto one line (runs of spaces, tabs and newlines become one
    space), leaving text inside quotes untouched, and drop a trailing semicolon."""
    sql = strip_comments(sql)
    out, quote, prev_space = [], None, False
    for ch in sql.strip():
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"`":
            quote = ch
        if ch.isspace():
            if not prev_space:
                out.append(" ")
            prev_space = True
            continue
        prev_space = False
        out.append(ch)
    return "".join(out).strip().rstrip(";").strip()


def target(sql: str) -> str:
    """The answer the model is trained to give: the same JSON the harness parses."""
    return json.dumps({"sql": one_line(sql)}, ensure_ascii=False)
