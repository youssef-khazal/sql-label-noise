"""Access to the BIRD Mini-Dev databases (SQLite): questions, schema text, safe read-only execution."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIRD = ROOT / "data" / "raw" / "minidev" / "MINIDEV"
# Corrected reference queries for Mini-Dev (Arcwise-Plat-SQL, Jin et al., VLDB 2026, CC BY-SA 4.0).
# With SQLAGENT_DATA=fixed, questions, hints and reference queries come from that file.
FIXED_FILE = ROOT / "data" / "raw" / "arcwise" / "arcwise_plat_sql_only_with_diff.json"
FIXED = os.environ.get("SQLAGENT_DATA", "original") == "fixed"

# Databases are split once, by database, so that every choice (prompts, thresholds) is made on the
# development half and judged on databases the agent was never tuned on.
DEV_DBS = ["california_schools", "card_games", "debit_card_specializing", "formula_1", "student_club", "toxicology"]
TEST_DBS = ["codebase_community", "european_football_2", "financial", "superhero", "thrombosis_prediction"]


def questions(split: str | None = None, fixed: bool | None = None) -> list[dict]:
    """The 498 distinct Mini-Dev questions (id, db_id, question, evidence, gold SQL, difficulty).
    fixed=True (default: SQLAGENT_DATA=fixed) takes question, hint and reference query from the
    corrected file; the ids, databases and difficulty labels are the same."""
    qs = json.loads((BIRD / "mini_dev_sqlite.json").read_text(encoding="utf-8"))
    seen = set()   # the file lists two questions twice (ids 137 and 138): 498 distinct questions
    qs = [q for q in qs if not (q["question_id"] in seen or seen.add(q["question_id"]))]
    if FIXED if fixed is None else fixed:
        fx = {int(x["question_id"]): x for x in json.loads(FIXED_FILE.read_text(encoding="utf-8"))}
        qs = [{**q, **{k: fx[q["question_id"]][k] for k in ("question", "evidence", "SQL")}} for q in qs]
    if split == "dev":
        return [q for q in qs if q["db_id"] in DEV_DBS]
    if split == "test":
        return [q for q in qs if q["db_id"] in TEST_DBS]
    return qs


def db_path(db_id: str) -> Path:
    return BIRD / "dev_databases" / db_id / f"{db_id}.sqlite"


def connect(db_id: str) -> sqlite3.Connection:
    """Read-only connection: the agent can never change a database."""
    return sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True, check_same_thread=False)


def execute(db_id: str, sql: str, timeout: float = 30.0, max_rows: int = 100_000) -> dict:
    """Run one query. Returns {"ok": True, "rows": [...], "columns": [...]} or {"ok": False, "error": "..."}.
    The query is interrupted after `timeout` seconds."""
    con = connect(db_id)
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    deadline = time.time() + timeout   # second guard, checked by SQLite itself every 100,000 steps
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 100_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        cols = [d[0] for d in cur.description] if cur.description else []
        return {"ok": True, "rows": rows[:max_rows], "columns": cols, "truncated": len(rows) > max_rows}
    except (sqlite3.Error, sqlite3.Warning) as e:   # Warning: e.g. two statements in one query (Python < 3.12)
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        timer.cancel()
        con.close()


DESCRIBE = os.environ.get("SQLAGENT_DESCRIBE", "0") == "1"


def descriptions(db_id: str) -> dict:
    """BIRD's data dictionary for a database: {(table, column): "meaning; values"}, lower-case keys.
    Only text that adds to the column name is kept (meaning, then the description of its values)."""
    import csv
    out = {}
    folder = BIRD / "dev_databases" / db_id / "database_description"
    for f in sorted(folder.glob("*.csv")):
        raw = f.read_bytes()
        for enc in ("utf-8-sig", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        for r in csv.DictReader(text.splitlines()):
            r = {(k or "").strip().lower(): " ".join((v or "").split()) for k, v in r.items()}
            col = r.get("original_column_name", "")
            if not col:
                continue
            parts = []
            for key in ("column_description", "value_description"):
                v = r.get(key, "")
                if v and v.lower() not in {col.lower(), r.get("column_name", "").lower()} and v not in parts:
                    parts.append(v)
            if r.get("column_name") and r["column_name"].lower() != col.lower():
                parts.insert(0, r["column_name"])
            if parts:
                out[(f.stem.lower(), col.lower())] = "; ".join(parts)[:300]
    return out


def schema_text(db_id: str, samples: int = 3) -> str:
    """The database described for the model: one CREATE-like block per table, with column types,
    keys and a few example values per column. With SQLAGENT_DESCRIBE=1, each column also carries its
    meaning from BIRD's data dictionary (database_description/*.csv)."""
    desc = descriptions(db_id) if DESCRIBE else {}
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
            meaning = desc.get((t.lower(), name.lower()))
            lines.append(f'  "{name}" {typ or "TEXT"}{extra},  -- ' + (f"{meaning}. " if meaning else "") + f"e.g. {ex}")
        out.append(f'CREATE TABLE "{t}" (\n' + "\n".join(lines) + "\n);")
    con.close()
    return "\n\n".join(out)
