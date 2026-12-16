"""Local structured memories with explicit mutations and opt-in recall."""

import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager
from pathlib import Path

from examples.nvd_actions import confirm, valid_text


def private_root():
    home = Path(os.environ["OPENJARVIS_HOME"])
    if not home.is_absolute() or home.is_symlink():
        raise ValueError
    root = home.resolve() / "memory"
    if root.is_symlink() or any((p / ".git").exists() for p in [root, *root.parents]):
        raise ValueError
    for directory in (home, root):
        directory.mkdir(mode=0o700, exist_ok=True)
        meta = directory.lstat()
        if (
            not stat.S_ISDIR(meta.st_mode)
            or meta.st_uid != os.getuid()
            or meta.st_mode & 0o077
        ):
            raise ValueError
    return root


@contextmanager
def database():
    path = private_root() / "explicit.sqlite3"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        meta = os.fstat(fd)
        if (
            not stat.S_ISREG(meta.st_mode)
            or meta.st_uid != os.getuid()
            or meta.st_nlink != 1
            or meta.st_mode & 0o077
        ):
            raise ValueError
    finally:
        os.close(fd)
    with closing(sqlite3.connect(path, timeout=2)) as db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE IF NOT EXISTS memories("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL,"
            "created TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        db.row_factory = sqlite3.Row
        db.create_function(
            "fold", 1, lambda s: s.casefold() if isinstance(s, str) else ""
        )
        db.execute("BEGIN IMMEDIATE")
        fields = {r[1] for r in db.execute("PRAGMA table_info(memories)")}
        if not {"id", "created", "body"} <= fields:
            raise ValueError
        for name, default in (
            ("category", ""),
            ("source", "manual"),
            ("tags", ""),
            ("modified", ""),
        ):
            if name not in fields:
                db.execute(
                    f"ALTER TABLE memories ADD COLUMN {name} TEXT DEFAULT '{default}'"
                )
        db.execute("UPDATE memories SET modified=created WHERE modified=''")
        db.commit()
        with db:
            yield db


CATEGORIES = ("preferences", "projects", "personal", "tasks", "technical", "notes")
META = re.compile(r"^\[([a-z]+)((?: #[\w-]{1,32}){0,8})\] (.+)$", re.S)
HELP = (
    "/memory save [notes #tag] TEXT | search TEXT | list | inspect ID | "
    "edit ID TEXT | forget ID. Category and tags optional. Categories: "
    + ", ".join(CATEGORIES)
)


def clean(row):
    return (
        isinstance(row["id"], int)
        and valid_text(row["body"])
        and all(
            isinstance(row[k], str)
            for k in ("category", "source", "tags", "created", "modified")
        )
    )


def inspect(row):
    return (
        f"{row['id']}  {row['body']}\nCategory {row['category'] or 'none'} "
        f"{row['tags']} | Source {row['source']}\n"
        f"Created {row['created']} UTC | Modified {row['modified']} UTC"
    )


def ranked(db, query, limit=3):
    stop = set(
        (
            "what which the and you about are can was how does that this for "
            "have remember tell know from please"
        ).split()
    )
    words = list(
        dict.fromkeys(
            w
            for w in re.findall(r"\w+", query.casefold())
            if len(w) > 2 and w not in stop
        )
    )[:12]
    if not words:
        return []
    score = " + ".join("(instr(fold(body || ' ' || tags), ?) > 0)" for _ in words)
    rows = db.execute(
        f"SELECT *, {score} AS score FROM memories "
        "WHERE score > 0 ORDER BY score DESC, modified DESC, id DESC LIMIT ?",
        (*words, limit),
    )
    return [dict(r) for r in rows if clean(r)]


def recall(query):
    # An empty opt-in lookup should not create a store.
    if not (
        Path(os.environ.get("OPENJARVIS_HOME", ".")) / "memory/explicit.sqlite3"
    ).is_file():
        return []
    try:
        with database() as db:
            return [
                dict(id=r["id"], category=r["category"][:32], body=r["body"][:240])
                for r in ranked(db, query)
            ]
    except (sqlite3.Error, OSError, ValueError, KeyError):
        return []


def change(db, approve, verb, row, value):
    match = META.fullmatch(value)
    if match:
        category, tags, body = match.groups()
        if category not in CATEGORIES:
            return HELP
        tags = " ".join(dict.fromkeys(tags.split()))
    else:
        if value.startswith("["):
            return HELP
        category, tags, body = (
            (row["category"], row["tags"], value) if row else ("", "", value)
        )
    if not valid_text(body):
        return HELP
    ident = row["id"] if row else 0

    def duplicate():
        return db.execute(
            "SELECT id FROM memories WHERE fold(body)=? AND id!=?",
            (body.casefold(), ident),
        ).fetchone()

    if duplicate():
        return "Duplicate memory. No change."
    previous = inspect(row) + "\n" if row else ""
    similar = [r for r in ranked(db, body) if r["id"] != ident]
    if similar:
        previous += (
            "Related entries retained. Check for conflicts:\n"
            + "\n".join(inspect(r) for r in similar)
            + "\n"
        )
    if not approve(
        f"{previous}{verb} in local plaintext memory [{category} {tags}] {body}"
    ):
        return "Cancelled."
    db.execute("BEGIN IMMEDIATE")
    if duplicate():
        return "Duplicate memory. No change."
    if row:
        if lookup(db, ident) != row:
            return "Memory changed."
        db.execute(
            "UPDATE memories SET body=?,category=?,tags=?,modified="
            "strftime('%Y-%m-%d %H:%M:%f','now') WHERE id=?",
            (body, category, tags, ident),
        )
        return f"Edited memory {ident}."
    saved = db.execute(
        "INSERT INTO memories(body,category,tags,modified) "
        "VALUES(?,?,?,CURRENT_TIMESTAMP)",
        (body, category, tags),
    )
    return f"Saved memory {saved.lastrowid}."


def lookup(db, ident):
    row = db.execute("SELECT * FROM memories WHERE id=?", (ident,)).fetchone()
    if row is not None and not clean(row):
        raise ValueError
    return row


def memory(line, approve=None):
    approve = approve or confirm
    verb, _, value = line.partition(" ")[2].strip().partition(" ")
    value = value.strip()
    ident = None
    if verb in ("forget", "inspect", "edit"):
        token, _, value = value.partition(" ")
        if not re.fullmatch(r"[1-9][0-9]{0,17}", token):
            return HELP
        ident = int(token)
    if verb in ("save", "edit", "search"):
        if not valid_text(value):
            return HELP
    elif verb not in ("list", "inspect", "forget") or value:
        return HELP
    try:
        path = Path(os.environ["OPENJARVIS_HOME"]) / "memory/explicit.sqlite3"
        if verb == "save" and not path.exists():
            if not approve("Save in local plaintext memory: " + value):
                return "Cancelled."

            def already_reviewed(description):
                return (
                    approve(description)
                    if "Related entries retained" in description
                    else True
                )

            with database() as db:
                return change(db, already_reviewed, verb, None, value)
        with database() as db:
            row = lookup(db, ident) if ident else None
            if ident and not row:
                return "Memory not found."
            if verb == "inspect":
                return inspect(row)
            if verb in ("save", "edit"):
                return change(db, approve, verb, row, value)
            if verb == "forget":
                if not approve("Forget memory " + inspect(row)):
                    return "Cancelled."
                db.execute("BEGIN IMMEDIATE")
                if lookup(db, ident) != row:
                    return "Memory changed."
                db.execute("DELETE FROM memories WHERE id=?", (ident,))
                return f"Forgot memory {ident}."
            rows = db.execute(
                "SELECT * FROM memories WHERE instr(fold(body || ' ' || "
                "tags || ' ' || category),?) ORDER BY id DESC",
                (value.casefold(),),
            )
            return (
                "\n".join(f"{r['id']}  {r['body']}" for r in rows if clean(r))
                or "No matching memories."
            )
    except (sqlite3.Error, OSError, ValueError, KeyError):
        return "Memory unavailable. Check the private development directory."
