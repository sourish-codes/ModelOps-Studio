"""Durable, transactional local metadata. Artifacts are stored separately."""

from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sqlite3
import uuid
from typing import Iterator, Any


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def uid() -> str:
    return uuid.uuid4().hex


class Transaction:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def get(self, collection: str, record_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT data FROM records WHERE collection=? AND record_id=?", (collection, record_id)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, collection: str) -> list[dict]:
        return [
            json.loads(row[0])
            for row in self.conn.execute(
                "SELECT data FROM records WHERE collection=? ORDER BY created_at DESC, record_id DESC", (collection,)
            )
        ]

    def put(self, collection: str, record_id: str, obj: dict) -> dict:
        if not isinstance(obj, dict):
            raise ValueError("Record must be an object")
        if not collection or not record_id:
            raise ValueError("Missing record identity")
        payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stamp = now()
        self.conn.execute(
            "INSERT INTO records(collection,record_id,data,created_at,updated_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(collection,record_id) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at",
            (collection, record_id, payload, stamp, stamp),
        )
        return obj

    def audit(self, actor: str, event: str, resource: str, details: dict | None = None) -> dict:
        record_id = uid()
        return self.put(
            "audit",
            record_id,
            {
                "id": record_id,
                "actor": str(actor)[:100],
                "event": str(event)[:120],
                "resource": str(resource)[:200],
                "details": details or {},
                "created_at": now(),
            },
        )

    def delete(self, collection: str, record_id: str) -> None:
        self.conn.execute("DELETE FROM records WHERE collection=? AND record_id=?", (collection, record_id))


class Store:
    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = self.root / "metadata.sqlite3"
        with self._connection() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=FULL")
            c.executescript("""
                CREATE TABLE IF NOT EXISTS records (
                    collection TEXT NOT NULL, record_id TEXT NOT NULL,
                    data TEXT NOT NULL CHECK(json_valid(data)),
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(collection, record_id)
                );
                CREATE INDEX IF NOT EXISTS records_collection_time ON records(collection, created_at DESC);
                CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            """)
            c.execute("INSERT OR IGNORE INTO schema_migrations VALUES(?,?)", (1, now()))
        if os.name != "nt":
            os.chmod(self.db, 0o600)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db, timeout=30, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[Transaction]:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield Transaction(conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def get(self, collection: str, record_id: str) -> dict | None:
        with self._connection() as c:
            return Transaction(c).get(collection, record_id)

    def list(self, collection: str) -> list[dict]:
        with self._connection() as c:
            return Transaction(c).list(collection)

    def put(self, collection: str, record_id: str, obj: dict) -> dict:
        with self.transaction() as t:
            return t.put(collection, record_id, obj)

    def delete(self, collection: str, record_id: str) -> None:
        with self.transaction() as t:
            t.delete(collection, record_id)

    def audit(self, actor: str, event: str, resource: str, details: dict | None = None) -> dict:
        record_id = uid()
        record = {
            "id": record_id,
            "actor": str(actor)[:100],
            "event": str(event)[:120],
            "resource": str(resource)[:200],
            "details": details or {},
            "created_at": now(),
        }
        return self.put("audit", record_id, record)
