"""Explicit, local-only user memories. No automatic capture or model access."""

import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager
from pathlib import Path

from examples.nvd_actions import confirm, valid_text

HELP = "/memory save TEXT | /memory search TEXT | /memory list | /memory forget ID"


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
        with db:
            yield db


def memory(line):
    _, _, request = line.partition(" ")
    verb, _, value = request.strip().partition(" ")
    value = value.strip()
    if verb in ("save", "search"):
        if not valid_text(value):
            return HELP
    elif verb == "forget":
        if not re.fullmatch(r"[1-9][0-9]{0,17}", value):
            return HELP
    elif verb != "list" or value:
        return HELP
    if verb == "save" and not confirm("Save in local plaintext memory: " + value):
        return "Cancelled."
    try:
        with database() as db:
            if verb == "save":
                row = db.execute("INSERT INTO memories(body) VALUES(?)", (value,))
                return f"Saved memory {row.lastrowid}."
            if verb == "forget":
                row = db.execute(
                    "SELECT body FROM memories WHERE id=?", (int(value),)
                ).fetchone()
                if row is None:
                    return "Memory not found."
                if not confirm(f"Forget memory {value}: {row[0]}"):
                    return "Cancelled."
                deleted = db.execute(
                    "DELETE FROM memories WHERE id=? AND body=?", (int(value), row[0])
                )
                return (
                    f"Forgot memory {value}."
                    if deleted.rowcount == 1
                    else "Memory changed."
                )
            rows = db.execute("SELECT id,body FROM memories ORDER BY id DESC")
            return (
                "\n".join(
                    f"{ident}  {body}"
                    for ident, body in rows
                    if value.casefold() in body.casefold()
                )
                or "No matching memories."
            )
    except (sqlite3.Error, OSError, ValueError, KeyError):
        return "Memory unavailable. Check the private development directory."
