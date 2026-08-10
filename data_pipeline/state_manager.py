"""
Shared state manager for the Aion data pipeline.

Handles:
- Resume: tracks what's already been fetched so restarts don't redo work
- Dedup: content-hash based, so identical content from different URLs/sources
  is only kept once
- Crash safety: state is written incrementally (append-only log + periodic
  snapshot), so a kill -9 or Colab/Kaggle disconnect loses at most a few
  seconds of progress, never the whole run

Design note: we use a SQLite DB instead of a JSON file because we expect
tens of thousands to millions of entries (Stack v2 alone is huge), and
JSON would require loading the whole state into memory and rewriting the
whole file on every checkpoint. SQLite gives us cheap incremental writes
and cheap "have I seen this before" lookups.
"""

import sqlite3
import hashlib
import time
import os
import threading
from contextlib import contextmanager


class StateManager:
    def __init__(self, db_path):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._local = threading.local()
        self._init_db()

    def _get_conn(self):
        # One connection per thread; SQLite connections aren't thread-safe
        # to share directly.
        if not hasattr(self._local, "conn"):
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")  # allows concurrent read+write
            conn.execute("PRAGMA synchronous=NORMAL")  # durable enough, faster than FULL
            self._local.conn = conn
        return self._local.conn

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS fetched (
                source_id TEXT PRIMARY KEY,   -- unique id per source item (url, dataset shard id, etc)
                source_type TEXT NOT NULL,    -- 'crawl' or 'download'
                status TEXT NOT NULL,         -- 'done', 'failed', 'in_progress'
                content_hash TEXT,            -- sha256 of normalized content, null until done
                bytes INTEGER,
                fetched_at REAL,
                error TEXT
            );

            CREATE TABLE IF NOT EXISTS content_hashes (
                content_hash TEXT PRIMARY KEY,  -- first-seen wins; dedup enforced here
                first_source_id TEXT NOT NULL,
                seen_at REAL
            );

            CREATE INDEX IF NOT EXISTS idx_status ON fetched(status);
            CREATE INDEX IF NOT EXISTS idx_source_type ON fetched(source_type);
            """
        )
        conn.commit()

    # ---------- resume logic ----------

    def already_done(self, source_id):
        """Check if this source_id was already successfully fetched. Resume uses this."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT status FROM fetched WHERE source_id = ?", (source_id,)
        ).fetchone()
        return row is not None and row[0] == "done"

    def mark_in_progress(self, source_id, source_type):
        conn = self._get_conn()
        conn.execute(
            """INSERT INTO fetched (source_id, source_type, status, fetched_at)
               VALUES (?, ?, 'in_progress', ?)
               ON CONFLICT(source_id) DO UPDATE SET status='in_progress', fetched_at=?""",
            (source_id, source_type, time.time(), time.time()),
        )
        conn.commit()

    def mark_done(self, source_id, content_hash, num_bytes):
        conn = self._get_conn()
        conn.execute(
            """UPDATE fetched SET status='done', content_hash=?, bytes=?, fetched_at=?
               WHERE source_id = ?""",
            (content_hash, num_bytes, time.time(), source_id),
        )
        conn.commit()

    def mark_failed(self, source_id, error):
        conn = self._get_conn()
        conn.execute(
            """UPDATE fetched SET status='failed', error=?, fetched_at=? WHERE source_id = ?""",
            (str(error)[:500], time.time(), source_id),
        )
        conn.commit()

    def get_failed(self, source_type=None):
        """Pull the retry queue. Called at the start of each run before new work."""
        conn = self._get_conn()
        if source_type:
            rows = conn.execute(
                "SELECT source_id FROM fetched WHERE status='failed' AND source_type=?",
                (source_type,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT source_id FROM fetched WHERE status='failed'"
            ).fetchall()
        return [r[0] for r in rows]

    def get_stuck_in_progress(self, source_type=None, older_than_seconds=3600):
        """
        Find items stuck at 'in_progress' from a previous run that crashed mid-fetch.
        These are neither done nor failed -- they need to be retried, not skipped.
        """
        conn = self._get_conn()
        cutoff = time.time() - older_than_seconds
        if source_type:
            rows = conn.execute(
                "SELECT source_id FROM fetched WHERE status='in_progress' AND source_type=? AND fetched_at < ?",
                (source_type, cutoff),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT source_id FROM fetched WHERE status='in_progress' AND fetched_at < ?",
                (cutoff,),
            ).fetchall()
        return [r[0] for r in rows]

    # ---------- dedup logic ----------

    def hash_content(self, content_bytes):
        return hashlib.sha256(content_bytes).hexdigest()

    def is_duplicate(self, content_hash):
        """True if this exact content has already been kept from another source."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT first_source_id FROM content_hashes WHERE content_hash = ?",
            (content_hash,),
        ).fetchone()
        return row is not None

    def register_content(self, content_hash, source_id):
        """Record that this content_hash is now claimed by source_id (first-seen wins)."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR IGNORE INTO content_hashes (content_hash, first_source_id, seen_at)
               VALUES (?, ?, ?)""",
            (content_hash, source_id, time.time()),
        )
        conn.commit()

    # ---------- stats ----------

    def stats(self, source_type=None):
        conn = self._get_conn()
        where = "WHERE source_type = ?" if source_type else ""
        params = (source_type,) if source_type else ()
        rows = conn.execute(
            f"SELECT status, COUNT(*), COALESCE(SUM(bytes),0) FROM fetched {where} GROUP BY status",
            params,
        ).fetchall()
        return {status: {"count": count, "bytes": total_bytes} for status, count, total_bytes in rows}

    def total_unique_bytes(self):
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COALESCE(SUM(bytes),0) FROM fetched WHERE status='done'"
        ).fetchone()
        return row[0]
