"""Local transactional records, content-addressed artifacts, approvals, and audit."""

import json
import os
import sqlite3
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta

from .schema import ArtifactRef, Plan
from .worker import canonical, digest

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    namespace TEXT NOT NULL, id TEXT NOT NULL, fingerprint TEXT NOT NULL,
    kind TEXT NOT NULL, search TEXT NOT NULL, source TEXT NOT NULL, target TEXT NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY (namespace, id)
);
CREATE INDEX IF NOT EXISTS records_filter ON records(namespace, fingerprint, kind, id);
CREATE INDEX IF NOT EXISTS records_source ON records(namespace, source, id);
CREATE INDEX IF NOT EXISTS records_target ON records(namespace, target, id);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY, payload TEXT NOT NULL, created TEXT NOT NULL,
    expires TEXT, consumed TEXT
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY, time TEXT NOT NULL, action TEXT NOT NULL, subject TEXT NOT NULL
);
"""


def now():
    return datetime.now(UTC)


class SQLiteRecords:
    def __init__(self, connection):
        self.connection = connection

    def get(self, namespace, key):
        row = self.connection.execute(
            "SELECT payload FROM records WHERE namespace=? AND id=?", (namespace, key)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, namespace, key, payload, *, fp="", kind="", search="", source="", target=""):
        self.connection.execute(
            """INSERT INTO records VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(namespace,id) DO UPDATE SET payload=excluded.payload,
               fingerprint=excluded.fingerprint, kind=excluded.kind, search=excluded.search,
               source=excluded.source, target=excluded.target""",
            (
                namespace,
                key,
                fp,
                kind,
                search.casefold(),
                source,
                target,
                canonical(payload).decode(),
            ),
        )

    def parents(self, source, limit):
        rows = self.connection.execute(
            """SELECT target FROM records WHERE namespace='edge'
               AND source=? AND kind='belongs_to' ORDER BY id LIMIT ?""",
            (source, limit),
        )
        return [row[0] for row in rows]

    def scan(self, namespace, *, fp=None, kind=None, query="", anchor=None, after="", limit=50):
        rows = self.connection.execute(
            """SELECT id, payload FROM records WHERE namespace=? AND id>?
               AND (? IS NULL OR fingerprint=?) AND (? IS NULL OR kind=?)
               AND (?='' OR instr(search,?)>0) AND (? IS NULL OR source=? OR target=?)
               ORDER BY id LIMIT ?""",
            (
                namespace,
                after,
                fp,
                fp,
                kind,
                kind,
                query.casefold(),
                query.casefold(),
                anchor,
                anchor,
                anchor,
                limit,
            ),
        )
        return [(key, json.loads(payload)) for key, payload in rows]

    def proofs(self, *, after, limit, query, filters):
        condition = ["namespace='proof'", "id>?"]
        params = [after]
        for field in ("fingerprint", "kind", "source", "target"):
            if filters.get(field) is not None:
                condition.append(f"{field}=?")
                params.append(filters[field])
        if query:
            condition.append("instr(search,?)>0")
            params.append(query.casefold())
        where = " AND ".join(condition)
        # Column names come from a fixed list. All request values are bound parameters.
        statement = f"SELECT id,payload FROM records WHERE {where} ORDER BY id LIMIT ?"  # nosec B608
        rows = self.connection.execute(statement, (*params, limit))
        return [(key, json.loads(payload)) for key, payload in rows]

    def proof_verdicts(self, scope_id):
        return self.connection.execute(
            """SELECT kind, json_extract(payload,'$.trusted') AS trusted, count(*)
               FROM records WHERE namespace='proof' AND target=?
               GROUP BY kind, trusted""",
            (scope_id,),
        ).fetchall()


class LocalStore:
    def __init__(self, settings):
        self.root = settings.state
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.root / "atlas.sqlite3"
        self.capacity = settings.limits.storage_mib * 2**20
        self.bulk_timeout = settings.limits.timeout_seconds
        if not self.path.exists():
            with suppress(FileExistsError):
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("Atlas database must be a regular file")
        with self.transaction(write=True) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] not in {0, 1}:
                raise ValueError("Unsupported atlas database schema")
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    db.execute(statement)
            db.execute("PRAGMA user_version=1")

    @contextmanager
    def transaction(self, write=False):
        db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            pages = self.capacity // db.execute("PRAGMA page_size").fetchone()[0]
            current = db.execute("PRAGMA page_count").fetchone()[0]
            if write and current > pages:
                raise ValueError("Atlas database exceeds its configured storage budget")
            db.execute(f"PRAGMA max_page_count={pages:d}")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_FULL:
                raise ValueError("Atlas storage budget exhausted") from None
            raise
        finally:
            db.close()

    @contextmanager
    def records(self, write=False, *, consistent=False, timeout=None):
        with self.transaction(write) as db:
            yield SQLiteRecords(db)

    def put_artifact(self, kind, payload):
        envelope = {"kind": kind, "payload": payload}
        data = canonical(envelope)
        if len(data) > 1024 * 1024:
            raise ValueError("Artifact exceeds the one MiB per-object budget")
        key = digest(envelope)
        with self.transaction(write=True) as db:
            db.execute("INSERT OR IGNORE INTO artifacts VALUES (?,?,?)", (key, kind, data))
        return ArtifactRef(id=key, kind=kind, size_bytes=len(data))

    def artifact(self, key):
        with self.transaction() as db:
            row = db.execute("SELECT payload FROM artifacts WHERE id=?", (key,)).fetchone()
        if row is None:
            raise ValueError("Artifact does not exist")
        return row[0]

    def save_plan(self, plan):
        with self.transaction(write=True) as db:
            db.execute(
                "INSERT OR IGNORE INTO plans(id,payload,created) VALUES (?,?,?)",
                (plan.id, plan.model_dump_json(), now().isoformat()),
            )
            self._audit(db, "plan", plan.id)

    def plan(self, ident):
        with self.transaction() as db:
            row = db.execute("SELECT payload FROM plans WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise ValueError("Plan does not exist")
        return Plan.model_validate_json(row[0])

    def approve(self, ident, minutes=15):
        stamp = now()
        with self.transaction(write=True) as db:
            updated = db.execute(
                "UPDATE plans SET expires=? WHERE id=? AND consumed IS NULL",
                ((stamp + timedelta(minutes=minutes)).isoformat(), ident),
            )
            if updated.rowcount != 1:
                raise ValueError("Plan is missing or its approval was consumed")
            self._audit(db, "approve", ident)

    def consume(self, ident):
        stamp = now().isoformat()
        with self.transaction(write=True) as db:
            updated = db.execute(
                """UPDATE plans SET consumed=?
                   WHERE id=? AND expires>? AND consumed IS NULL""",
                (stamp, ident, stamp),
            )
            if updated.rowcount != 1:
                raise ValueError("An active, unused operator approval is required")
            self._audit(db, "consume", ident)

    @staticmethod
    def _audit(db, action, subject):
        db.execute(
            "INSERT INTO audit(time, action, subject) VALUES (?,?,?)",
            (now().isoformat(), action, subject),
        )

    def audit(self, action, subject):
        with self.transaction(write=True) as db:
            self._audit(db, action, subject)
