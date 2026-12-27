"""SQLite storage: users, documents, quiz questions, attempts, spaced repetition, analytics, request metrics."""
import json
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager

from . import config

INTERVAL_DAYS = [0, 1, 2, 4, 8, 16]  # Leitner box 0..5 -> days until the next review

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE, name TEXT,
    pw_hash TEXT, role TEXT, created REAL);
CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, name TEXT, pages INT, chunks INT, uploaded REAL,
    owner_id INT DEFAULT 0, shared INT DEFAULT 0, ocr_pages INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS questions(id INTEGER PRIMARY KEY AUTOINCREMENT, doc_ids TEXT, topic TEXT, question TEXT,
    options TEXT, answer_index INT, explanation TEXT, page INT, box INT DEFAULT 0, due REAL DEFAULT 0,
    created REAL, user_id INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, question_id INT, correct INT, ts REAL);
CREATE TABLE IF NOT EXISTS requests(id INTEGER PRIMARY KEY AUTOINCREMENT, route TEXT, status INT, ms REAL, ts REAL);
"""


@contextmanager
def db():
    os.makedirs(os.path.dirname(config.DB_PATH) or ".", exist_ok=True)
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    try:
        yield c
        c.commit()
    finally:
        c.close()


# ---------- users ----------
def create_user(email, name, pw_hash, role="student"):
    try:
        with db() as c:
            cur = c.execute("INSERT INTO users(email,name,pw_hash,role,created) VALUES(?,?,?,?,?)",
                            (email.lower().strip(), name.strip(), pw_hash, role, time.time()))
            return cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError("This email is already registered.")


def get_user_by_email(email):
    with db() as c:
        r = c.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),)).fetchone()
    return dict(r) if r else None


def get_user(user_id):
    with db() as c:
        r = c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    return dict(r) if r else None


# ---------- documents ----------
def add_document(doc_id, name, pages, chunks, owner_id=0, shared=0, ocr_pages=0):
    with db() as c:
        c.execute("INSERT OR REPLACE INTO documents VALUES(?,?,?,?,?,?,?,?)",
                  (doc_id, name, pages, chunks, time.time(), owner_id, int(shared), ocr_pages))


def list_documents(user_id=None):
    """With a user id: that user's own documents plus documents shared by a teacher."""
    with db() as c:
        if user_id is None:
            rows = c.execute("SELECT * FROM documents ORDER BY uploaded DESC").fetchall()
        else:
            rows = c.execute("SELECT * FROM documents WHERE owner_id=? OR shared=1 ORDER BY uploaded DESC",
                             (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id):
    with db() as c:
        r = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    return dict(r) if r else None


def delete_document(doc_id):
    with db() as c:
        c.execute("DELETE FROM documents WHERE id=?", (doc_id,))


# ---------- questions and spaced repetition ----------
def add_questions(items, doc_ids, now=None, user_id=0):
    now = now if now is not None else time.time()
    ids = []
    with db() as c:
        for q in items:
            cur = c.execute(
                "INSERT INTO questions(doc_ids,topic,question,options,answer_index,explanation,page,box,due,created,user_id) "
                "VALUES(?,?,?,?,?,?,?,0,0,?,?)",
                (json.dumps(doc_ids or []), q["topic"], q["question"], json.dumps(q["options"]),
                 q["answer_index"], q.get("explanation", ""), q.get("page"), now, user_id))
            ids.append(cur.lastrowid)
    return ids


def public_question(row):
    """A question without its answer, safe to send to the browser before the student answers."""
    return {"id": row["id"], "topic": row["topic"], "question": row["question"], "options": json.loads(row["options"])}


def get_questions(ids):
    with db() as c:
        rows = [c.execute("SELECT * FROM questions WHERE id=?", (i,)).fetchone() for i in ids]
    return [r for r in rows if r]


def record_attempt(question_id, choice, now=None, user_id=None):
    now = now if now is not None else time.time()
    with db() as c:
        q = c.execute("SELECT * FROM questions WHERE id=?", (question_id,)).fetchone()
        if q is None or (user_id is not None and q["user_id"] != user_id):
            raise KeyError("unknown question")
        correct = int(choice == q["answer_index"])
        box = min(q["box"] + 1, 5) if correct else 0
        days = INTERVAL_DAYS[box]
        c.execute("UPDATE questions SET box=?, due=? WHERE id=?", (box, now + days * 86400, question_id))
        c.execute("INSERT INTO attempts(question_id,correct,ts) VALUES(?,?,?)", (question_id, correct, now))
    return {"correct": bool(correct), "answer_index": q["answer_index"], "explanation": q["explanation"],
            "page": q["page"], "box": box, "next_review_in_days": days}


def due_questions(limit=5, now=None, user_id=None):
    now = now if now is not None else time.time()
    sql = "SELECT * FROM questions WHERE due<=? AND id IN (SELECT question_id FROM attempts)"
    args = [now]
    if user_id is not None:
        sql += " AND user_id=?"
        args.append(user_id)
    with db() as c:
        return c.execute(sql + " ORDER BY due LIMIT ?", args + [limit]).fetchall()


def flashcards_tsv(user_id):
    """Tab-separated file that Anki (and most flashcard apps) can import: front, back, topic."""
    def clean(s):
        return re.sub(r"[\t\r\n]+", " ", str(s)).strip()
    with db() as c:
        rows = c.execute("SELECT * FROM questions WHERE user_id=? ORDER BY id", (user_id,)).fetchall()
    lines = []
    for r in rows:
        correct = json.loads(r["options"])[r["answer_index"]]
        back = clean(correct) + (" | " + clean(r["explanation"]) if r["explanation"] else "")
        lines.append(f"{clean(r['question'])}\t{back}\t{clean(r['topic'])}")
    return "\n".join(lines)


# ---------- analytics ----------
def topic_stats(user_id=None):
    sql = ("SELECT q.topic AS topic, COUNT(a.id) AS attempts, SUM(a.correct) AS correct "
           "FROM attempts a JOIN questions q ON q.id=a.question_id")
    args = []
    if user_id is not None:
        sql += " WHERE q.user_id=?"
        args.append(user_id)
    with db() as c:
        rows = c.execute(sql + " GROUP BY q.topic", args).fetchall()
    out = [{"topic": r["topic"], "attempts": r["attempts"], "correct": r["correct"] or 0,
            "accuracy": round((r["correct"] or 0) / r["attempts"], 3)} for r in rows]
    return sorted(out, key=lambda t: (t["accuracy"], -t["attempts"]))


def weakest_topics(n=1, user_id=None):
    return [t["topic"] for t in topic_stats(user_id)[:n] if t["accuracy"] < 0.8]


def dashboard(now=None, user_id=None):
    now = now if now is not None else time.time()
    where, args = ("", [])
    if user_id is not None:
        where, args = (" WHERE q.user_id=?", [user_id])
    with db() as c:
        tot = c.execute("SELECT COUNT(*) n, COALESCE(SUM(a.correct),0) ok FROM attempts a "
                        "JOIN questions q ON q.id=a.question_id" + where, args).fetchone()
        daily = c.execute("SELECT date(a.ts,'unixepoch') d, COUNT(*) n, SUM(a.correct) ok FROM attempts a "
                          "JOIN questions q ON q.id=a.question_id" + where + " GROUP BY d ORDER BY d DESC LIMIT 14",
                          args).fetchall()
        nq = c.execute("SELECT COUNT(*) FROM questions q" + where, args).fetchone()[0]
    due = len(due_questions(1000, now, user_id))
    return {
        "questions_generated": nq, "attempts": tot["n"],
        "accuracy": round(tot["ok"] / tot["n"], 3) if tot["n"] else None,
        "due_for_review": due, "topics": topic_stats(user_id),
        "daily": [{"date": r["d"], "attempts": r["n"], "accuracy": round((r["ok"] or 0) / r["n"], 3)} for r in reversed(daily)],
    }


def class_dashboard():
    """For teachers: which topics the students struggle with (students only, no names)."""
    with db() as c:
        rows = c.execute(
            "SELECT q.topic topic, COUNT(a.id) attempts, SUM(a.correct) correct, COUNT(DISTINCT q.user_id) students "
            "FROM attempts a JOIN questions q ON q.id=a.question_id JOIN users u ON u.id=q.user_id "
            "WHERE u.role='student' GROUP BY q.topic").fetchall()
        active = c.execute("SELECT COUNT(DISTINCT q.user_id) FROM attempts a JOIN questions q ON q.id=a.question_id "
                           "JOIN users u ON u.id=q.user_id WHERE u.role='student'").fetchone()[0]
    topics = [{"topic": r["topic"], "attempts": r["attempts"], "students": r["students"],
               "accuracy": round((r["correct"] or 0) / r["attempts"], 3)} for r in rows]
    return {"active_students": active, "topics": sorted(topics, key=lambda t: t["accuracy"])}


# ---------- request metrics ----------
def log_request(path, status, ms):
    route = re.sub(r"^(/api/documents)/.+", r"\1/{id}", path)
    with db() as c:
        c.execute("INSERT INTO requests(route,status,ms,ts) VALUES(?,?,?,?)", (route, status, ms, time.time()))


def percentile(values, p):
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def latency_summary():
    with db() as c:
        rows = c.execute("SELECT route, status, ms FROM requests ORDER BY id DESC LIMIT 5000").fetchall()
    by = {}
    for r in rows:
        d = by.setdefault(r["route"], {"ms": [], "errors": 0})
        d["ms"].append(r["ms"])
        d["errors"] += int(r["status"] >= 400)
    out = [{"route": k, "count": len(v["ms"]), "avg_ms": round(sum(v["ms"]) / len(v["ms"])),
            "p95_ms": round(percentile(v["ms"], 95)), "errors": v["errors"]} for k, v in by.items()]
    return sorted(out, key=lambda x: -x["count"])
