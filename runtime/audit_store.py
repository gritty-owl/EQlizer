"""SQLite WAL DPDP Audit Store & Cross-Call Protection Lock for EQlizer v3.3.

Privacy & Governance Rules:
- Zero audio or spoken-text fields exist anywhere in the schema.
- Cross-call account locks (`locked_accounts`) are created ONE-SHOT on a real distress
  lock transition as `SOFT_BOT_SUPPRESSION` (never resurrected mid-call after supervisor
  soft-resolution, and upgraded to confirmed hard cooloff/review only on explicit
  1-click agent confirmation). NEVER created for R-PERSISTENT-UNCERTAINTY,
  R-CORRUPT-STATE, or R-DEESCALATION-FAILED.
- `/erase` and `erase_borrower()` respect per-call `legal_hold` symmetrically across
  `audit_logs`, `agent_disputes`, `confirmed_crm_events`, and `locked_accounts`
  (minimal tokenized compliance decision retention, pending bank legal counsel sign-off).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from runtime.crm_policy import POLICY_VERSION
from runtime.schemas import (
    DEFAULT_MODEL_VERSION,
    GateContext,
    GateDecision,
    IdempotencyConflictError,
    LockStateConflictError,
)

SCHEMA_VERSION: int = 3

# Fallback lock TTLs when crm_spec is omitted
DEFAULT_COOLOFF_TTL_SEC: float = 7.0 * 86_400.0
DEFAULT_CLIFF_TTL_SEC: float = 24.0 * 3_600.0


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r})")
    return value.strip()


def _validate_optional_ttl(ttl_sec: float | None, name: str = "ttl_sec") -> float | None:
    if ttl_sec is None:
        return None
    if isinstance(ttl_sec, bool):
        raise ValueError(f"{name} must be finite > 0 (got {ttl_sec!r})")
    val = float(ttl_sec)
    import math
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite > 0 (got {ttl_sec!r})")
    return val

_AUDIT_INSERT_SQL = """
INSERT INTO audit_logs (
    ts_utc, call_id, borrower_token, loan_type, notice_version_id,
    consent_affect, model_version, action, reason_codes, queue_tier,
    latched_in_call, account_locked, legal_hold
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_CRM_EVENT_SELECT_COLS = """
id, ts_utc, call_id, borrower_token, endpoint, payload_json, queue_tier,
staged_action, confirmed_by, idempotency_key, request_hash,
policy_version, delivery_state, crm_stage_code, trigger_reason,
attempt_count, next_retry_ts_utc, last_error, external_crm_ref, supersedes_event_id
"""


def _row_to_crm_event(r: tuple) -> dict:
    return {
        "id": int(r[0]),
        "ts_utc": float(r[1]),
        "call_id": r[2],
        "borrower_token": r[3],
        "endpoint": r[4],
        "payload": json.loads(r[5]),
        "queue_tier": r[6],
        "staged_action": r[7],
        "confirmed_by": r[8],
        "idempotency_key": r[9],
        "request_hash": r[10],
        "policy_version": r[11],
        "delivery_state": r[12],
        "crm_stage_code": r[13],
        "trigger_reason": r[14],
        "attempt_count": int(r[15] or 0),
        "next_retry_ts_utc": float(r[16]) if r[16] is not None else None,
        "last_error": r[17],
        "external_crm_ref": r[18],
        "supersedes_event_id": int(r[19]) if r[19] is not None else None,
    }


def _add_column_if_missing(conn: sqlite3.Connection, table: str, col: str, ddl_type: str) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()}
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl_type};")


class DPDPAuditStore:
    def __init__(self, db_path: str | Path = ":memory:", audit_flush_batch_size: int = 10) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._pending_audit_rows: list[tuple] = []
        self._audit_flush_batch_size: int = max(int(audit_flush_batch_size), 1)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            else:
                self._conn.execute("COMMIT;")

    def _flush_pending_locked(self) -> int:
        """Flush buffered routine audit rows inside an active write transaction."""
        if not self._pending_audit_rows:
            return 0
        rows = self._pending_audit_rows
        self._pending_audit_rows = []
        self._conn.executemany(_AUDIT_INSERT_SQL, rows)
        return len(rows)

    def flush_audit_buffer(self) -> int:
        """Persist any buffered routine 1 Hz audit rows atomically to SQLite."""
        with self._lock:
            if not self._pending_audit_rows:
                return 0
            with self._write_tx():
                return self._flush_pending_locked()

    def _init_schema(self) -> None:
        with self._write_tx():
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    call_id TEXT NOT NULL,
                    borrower_token TEXT NOT NULL,
                    loan_type TEXT NOT NULL,
                    notice_version_id TEXT NOT NULL,
                    consent_affect INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason_codes TEXT NOT NULL,
                    queue_tier TEXT NOT NULL,
                    latched_in_call INTEGER NOT NULL,
                    account_locked INTEGER NOT NULL,
                    legal_hold INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS locked_accounts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    borrower_token TEXT NOT NULL,
                    locked_ts_utc REAL NOT NULL,
                    expires_ts_utc REAL DEFAULT NULL,
                    source_call_id TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    lock_mode TEXT NOT NULL DEFAULT 'SOFT_BOT_SUPPRESSION',
                    policy_version TEXT NOT NULL DEFAULT 'eqlizer-crm-policy-v1.0',
                    confirmed_by TEXT DEFAULT NULL,
                    resolved_by_supervisor TEXT DEFAULT NULL,
                    resolved_ts_utc REAL DEFAULT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS locked_accounts_migration_archive (
                    archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    archived_ts_utc REAL NOT NULL,
                    orig_id INTEGER,
                    borrower_token TEXT,
                    locked_ts_utc REAL,
                    expires_ts_utc REAL,
                    source_call_id TEXT,
                    reason_code TEXT,
                    lock_mode TEXT,
                    policy_version TEXT,
                    confirmed_by TEXT,
                    resolved_by_supervisor TEXT,
                    resolved_ts_utc REAL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_disputes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    call_id TEXT NOT NULL,
                    borrower_token TEXT NOT NULL,
                    dispute_reason TEXT NOT NULL,
                    cleared_uncertainty_hold INTEGER NOT NULL,
                    disputed_reason TEXT DEFAULT NULL,
                    disputed_by TEXT DEFAULT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS confirmed_crm_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    call_id TEXT NOT NULL,
                    borrower_token TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    queue_tier TEXT NOT NULL,
                    staged_action TEXT NOT NULL,
                    confirmed_by TEXT NOT NULL,
                    idempotency_key TEXT DEFAULT NULL,
                    request_hash TEXT DEFAULT NULL,
                    policy_version TEXT NOT NULL DEFAULT 'eqlizer-crm-policy-v1.0',
                    delivery_state TEXT NOT NULL DEFAULT 'CONFIRMED_LOCAL',
                    crm_stage_code TEXT DEFAULT NULL,
                    trigger_reason TEXT DEFAULT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_ts_utc REAL DEFAULT NULL,
                    last_error TEXT DEFAULT NULL,
                    external_crm_ref TEXT DEFAULT NULL,
                    supersedes_event_id INTEGER DEFAULT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS call_legal_holds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    borrower_token TEXT NOT NULL,
                    hold_reason TEXT NOT NULL,
                    created_ts_utc REAL NOT NULL,
                    expires_ts_utc REAL DEFAULT NULL,
                    released_ts_utc REAL DEFAULT NULL,
                    released_by TEXT DEFAULT NULL,
                    release_reason TEXT DEFAULT NULL
                );
                """
            )

            cur_ver = int(self._conn.execute("PRAGMA user_version;").fetchone()[0])
            if cur_ver < SCHEMA_VERSION:
                # Safe forward migration if opening an older demo DB whose locked_accounts lacked id/expires_ts_utc
                cols = {row[1] for row in self._conn.execute("PRAGMA table_info(locked_accounts);").fetchall()}
                if "id" not in cols:
                    self._conn.execute("ALTER TABLE locked_accounts RENAME TO locked_accounts_legacy;")
                    self._conn.execute(
                        """
                        CREATE TABLE locked_accounts (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            borrower_token TEXT NOT NULL,
                            locked_ts_utc REAL NOT NULL,
                            expires_ts_utc REAL DEFAULT NULL,
                            source_call_id TEXT DEFAULT NULL,
                            reason_code TEXT NOT NULL,
                            lock_mode TEXT NOT NULL DEFAULT 'SOFT_BOT_SUPPRESSION',
                            policy_version TEXT NOT NULL DEFAULT 'eqlizer-crm-policy-v1.0',
                            confirmed_by TEXT DEFAULT NULL,
                            resolved_by_supervisor TEXT DEFAULT NULL,
                            resolved_ts_utc REAL DEFAULT NULL
                        );
                        """
                    )
                    self._conn.execute(
                        """
                        INSERT INTO locked_accounts (
                            borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                            reason_code, resolved_by_supervisor, resolved_ts_utc
                        )
                        SELECT borrower_token, locked_ts_utc, NULL, source_call_id,
                               reason_code, resolved_by_supervisor, resolved_ts_utc
                        FROM locked_accounts_legacy;
                        """
                    )
                    self._conn.execute("DROP TABLE locked_accounts_legacy;")

                # Add missing columns to existing DB tables
                _add_column_if_missing(
                    self._conn, "locked_accounts", "lock_mode", "TEXT NOT NULL DEFAULT 'SOFT_BOT_SUPPRESSION'"
                )
                _add_column_if_missing(
                    self._conn,
                    "locked_accounts",
                    "policy_version",
                    f"TEXT NOT NULL DEFAULT '{POLICY_VERSION}'",
                )
                _add_column_if_missing(self._conn, "locked_accounts", "confirmed_by", "TEXT DEFAULT NULL")

                _add_column_if_missing(self._conn, "confirmed_crm_events", "idempotency_key", "TEXT DEFAULT NULL")
                _add_column_if_missing(self._conn, "confirmed_crm_events", "request_hash", "TEXT DEFAULT NULL")
                _add_column_if_missing(
                    self._conn,
                    "confirmed_crm_events",
                    "policy_version",
                    f"TEXT NOT NULL DEFAULT '{POLICY_VERSION}'",
                )
                _add_column_if_missing(
                    self._conn, "confirmed_crm_events", "delivery_state", "TEXT NOT NULL DEFAULT 'CONFIRMED_LOCAL'"
                )
                _add_column_if_missing(self._conn, "confirmed_crm_events", "crm_stage_code", "TEXT DEFAULT NULL")
                _add_column_if_missing(self._conn, "confirmed_crm_events", "trigger_reason", "TEXT DEFAULT NULL")
                _add_column_if_missing(
                    self._conn, "confirmed_crm_events", "attempt_count", "INTEGER NOT NULL DEFAULT 0"
                )
                _add_column_if_missing(self._conn, "confirmed_crm_events", "next_retry_ts_utc", "REAL DEFAULT NULL")
                _add_column_if_missing(self._conn, "confirmed_crm_events", "last_error", "TEXT DEFAULT NULL")
                _add_column_if_missing(self._conn, "confirmed_crm_events", "external_crm_ref", "TEXT DEFAULT NULL")
                _add_column_if_missing(
                    self._conn, "confirmed_crm_events", "supersedes_event_id", "INTEGER DEFAULT NULL"
                )

                _add_column_if_missing(self._conn, "agent_disputes", "disputed_reason", "TEXT DEFAULT NULL")
                _add_column_if_missing(self._conn, "agent_disputes", "disputed_by", "TEXT DEFAULT NULL")

                # Archive superseded duplicates (NEVER delete/touch rows with source_call_id IS NULL)
                dup_rows = self._conn.execute(
                    """
                    SELECT id, borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                           reason_code, lock_mode, policy_version, confirmed_by,
                           resolved_by_supervisor, resolved_ts_utc
                    FROM locked_accounts
                    WHERE source_call_id IS NOT NULL
                      AND id NOT IN (
                          SELECT MAX(id)
                          FROM locked_accounts
                          WHERE source_call_id IS NOT NULL
                          GROUP BY borrower_token, source_call_id
                      )
                    """
                ).fetchall()
                if dup_rows:
                    arch_ts = time.time()
                    self._conn.executemany(
                        """
                        INSERT INTO locked_accounts_migration_archive (
                            archived_ts_utc, orig_id, borrower_token, locked_ts_utc, expires_ts_utc,
                            source_call_id, reason_code, lock_mode, policy_version, confirmed_by,
                            resolved_by_supervisor, resolved_ts_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [(arch_ts, *r) for r in dup_rows],
                    )
                    dup_ids = [(r[0],) for r in dup_rows]
                    self._conn.executemany("DELETE FROM locked_accounts WHERE id = ?", dup_ids)

                # Unique and lookup indexes across all 5 tables
                self._conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_locked_accounts_token
                        ON locked_accounts (borrower_token, resolved_by_supervisor)
                    """
                )
                self._conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_locked_accounts_call
                        ON locked_accounts (borrower_token, source_call_id)
                        WHERE source_call_id IS NOT NULL
                    """
                )
                self._conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_crm_idempotency
                        ON confirmed_crm_events (idempotency_key)
                        WHERE idempotency_key IS NOT NULL
                    """
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_logs_call_id ON audit_logs (call_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_logs_token_hold ON audit_logs (borrower_token, legal_hold)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_confirmed_crm_call_id ON confirmed_crm_events (call_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_confirmed_crm_token ON confirmed_crm_events (borrower_token)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_confirmed_crm_outbox ON confirmed_crm_events (delivery_state, next_retry_ts_utc)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_agent_disputes_call_id ON agent_disputes (call_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_agent_disputes_token ON agent_disputes (borrower_token)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_archive_call_id ON locked_accounts_migration_archive (source_call_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_archive_token ON locked_accounts_migration_archive (borrower_token)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_call_legal_holds_call ON call_legal_holds (call_id, released_ts_utc)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_call_legal_holds_token ON call_legal_holds (borrower_token, released_ts_utc)"
                )
                if cur_ver < 3:
                    # Backfill legacy audit_logs.legal_hold = 1 rows into call_legal_holds
                    self._conn.execute(
                        """
                        INSERT INTO call_legal_holds (
                            call_id, borrower_token, hold_reason, created_ts_utc, expires_ts_utc
                        )
                        SELECT al.call_id, MIN(al.borrower_token), 'LEGACY_AUDIT_LEGAL_HOLD', MIN(al.ts_utc), NULL
                        FROM audit_logs al
                        WHERE al.legal_hold = 1
                          AND NOT EXISTS (
                              SELECT 1 FROM call_legal_holds lh WHERE lh.call_id = al.call_id
                          )
                        GROUP BY al.call_id
                        """
                    )
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

    def get_active_lock(self, borrower_token: str, now_ts: float | None = None) -> dict | None:
        """Return the active (unresolved & unexpired) cross-call lock record, or None."""
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                       reason_code, lock_mode, policy_version, confirmed_by
                FROM locked_accounts
                WHERE borrower_token = ?
                  AND resolved_by_supervisor IS NULL
                  AND (expires_ts_utc IS NULL OR expires_ts_utc > ?)
                ORDER BY id DESC
                LIMIT 1
                """,
                (borrower_token, now),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row[0]),
            "borrower_token": row[1],
            "locked_ts_utc": float(row[2]),
            "expires_ts_utc": float(row[3]) if row[3] is not None else None,
            "source_call_id": row[4],
            "reason_code": row[5],
            "lock_mode": row[6],
            "policy_version": row[7],
            "confirmed_by": row[8],
        }

    def is_account_locked(self, borrower_token: str, now_ts: float | None = None) -> bool:
        return self.get_active_lock(borrower_token, now_ts=now_ts) is not None

    def _insert_legal_hold_locked(
        self,
        call_id: str,
        borrower_token: str,
        hold_reason: str,
        now: float,
        ttl_sec: float | None = None,
    ) -> int:
        expires = now + ttl_sec if ttl_sec is not None else None
        cur = self._conn.execute(
            """
            INSERT INTO call_legal_holds (
                call_id, borrower_token, hold_reason, created_ts_utc, expires_ts_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (call_id, borrower_token, hold_reason, now, expires),
        )
        return int(cur.lastrowid)

    def _has_active_structured_hold_locked(self, call_id: str, now: float) -> bool:
        return (
            self._conn.execute(
                """
                SELECT 1 FROM call_legal_holds
                WHERE call_id = ?
                  AND released_ts_utc IS NULL
                  AND (expires_ts_utc IS NULL OR expires_ts_utc > ?)
                LIMIT 1
                """,
                (call_id, now),
            ).fetchone()
            is not None
        )

    def _is_call_held_locked(self, call_id: str, now: float) -> bool:
        has_rows = self._conn.execute(
            "SELECT 1 FROM call_legal_holds WHERE call_id = ? LIMIT 1",
            (call_id,),
        ).fetchone()
        if has_rows is not None:
            return self._has_active_structured_hold_locked(call_id, now)
        legacy = self._conn.execute(
            "SELECT 1 FROM audit_logs WHERE call_id = ? AND legal_hold = 1 LIMIT 1",
            (call_id,),
        ).fetchone()
        return legacy is not None

    def _held_call_ids_for_borrower_locked(self, borrower_token: str, now: float) -> list[str]:
        active_lh = {
            r[0]
            for r in self._conn.execute(
                """
                SELECT DISTINCT call_id
                FROM call_legal_holds
                WHERE borrower_token = ?
                  AND released_ts_utc IS NULL
                  AND (expires_ts_utc IS NULL OR expires_ts_utc > ?)
                """,
                (borrower_token, now),
            ).fetchall()
        }
        legacy_held = {
            r[0]
            for r in self._conn.execute(
                """
                SELECT DISTINCT al.call_id
                FROM audit_logs al
                WHERE al.borrower_token = ?
                  AND al.legal_hold = 1
                  AND NOT EXISTS (
                      SELECT 1 FROM call_legal_holds lh WHERE lh.call_id = al.call_id
                  )
                """,
                (borrower_token,),
            ).fetchall()
        }
        return sorted(active_lh | legacy_held)

    def place_legal_hold(
        self,
        call_id: str,
        borrower_token: str,
        hold_reason: str,
        ttl_sec: float | None = None,
        now_ts: float | None = None,
    ) -> int:
        """Place an auditable, optionally TTL-bounded legal hold on a call."""
        clean_call = _require_non_empty_str(call_id, "call_id")
        clean_token = _require_non_empty_str(borrower_token, "borrower_token")
        clean_reason = _require_non_empty_str(hold_reason, "hold_reason")
        clean_ttl = _validate_optional_ttl(ttl_sec, "ttl_sec")
        now = time.time() if now_ts is None else float(now_ts)
        with self._write_tx():
            self._flush_pending_locked()
            return self._insert_legal_hold_locked(clean_call, clean_token, clean_reason, now, clean_ttl)

    def release_legal_hold(
        self,
        call_id: str,
        released_by: str,
        release_reason: str,
        now_ts: float | None = None,
    ) -> int:
        """Release active legal holds for a call so DPDP §8(7) erasure may proceed."""
        clean_call = _require_non_empty_str(call_id, "call_id")
        clean_actor = _require_non_empty_str(released_by, "released_by")
        clean_reason = _require_non_empty_str(release_reason, "release_reason")
        now = time.time() if now_ts is None else float(now_ts)
        with self._write_tx():
            self._flush_pending_locked()
            cur = self._conn.execute(
                """
                UPDATE call_legal_holds
                SET released_ts_utc = ?, released_by = ?, release_reason = ?
                WHERE call_id = ? AND released_ts_utc IS NULL
                """,
                (now, clean_actor, clean_reason, clean_call),
            )
            al_cur = self._conn.execute(
                "UPDATE audit_logs SET legal_hold = 0 WHERE call_id = ? AND legal_hold = 1",
                (clean_call,),
            )
            return int(cur.rowcount) if cur.rowcount > 0 else int(al_cur.rowcount)

    def get_active_legal_holds(
        self,
        call_id: str | None = None,
        borrower_token: str | None = None,
        now_ts: float | None = None,
    ) -> list[dict]:
        """Return currently active (unreleased and unexpired) legal-hold records."""
        now = time.time() if now_ts is None else float(now_ts)
        clauses = ["released_ts_utc IS NULL", "(expires_ts_utc IS NULL OR expires_ts_utc > ?)"]
        params: list[object] = [now]
        if call_id is not None:
            clauses.append("call_id = ?")
            params.append(call_id)
        if borrower_token is not None:
            clauses.append("borrower_token = ?")
            params.append(borrower_token)
        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, call_id, borrower_token, hold_reason, created_ts_utc, expires_ts_utc
                FROM call_legal_holds
                WHERE {where_sql}
                ORDER BY id DESC
                """,
                tuple(params),
            ).fetchall()
        return [
            {
                "id": int(r[0]),
                "call_id": r[1],
                "borrower_token": r[2],
                "hold_reason": r[3],
                "created_ts_utc": float(r[4]),
                "expires_ts_utc": float(r[5]) if r[5] is not None else None,
            }
            for r in rows
        ]

    def log_decision(
        self,
        ctx: GateContext,
        dec: GateDecision,
        model_version: str = DEFAULT_MODEL_VERSION,
        legal_hold: bool = False,
        lock_ttl_sec: float | None = None,
        defer_sync: bool = False,
        legal_hold_ttl_sec: float | None = None,
        legal_hold_reason: str | None = None,
    ) -> None:
        clean_hold_ttl = _validate_optional_ttl(legal_hold_ttl_sec, "legal_hold_ttl_sec")
        now = time.time()
        row = (
            now,
            ctx.call_id,
            ctx.borrower_token,
            ctx.loan_type,
            ctx.consent.notice_version_id,
            int(ctx.consent.affect_analysis),
            model_version,
            dec.action,
            json.dumps(list(dec.reason_codes)),
            dec.queue_tier,
            int(dec.latched_in_call),
            int(dec.account_locked_sqlite),
            int(legal_hold),
        )
        can_defer = bool(
            defer_sync
            and not legal_hold
            and not dec.latched_in_call
            and not dec.account_locked_sqlite
            and not dec.lock_transition_triggered
            and dec.crm_staged_action is None
            and dec.action not in ("NO_INFERENCE_HUMAN_QUEUE", "BLOCK_OUTSIDE_CALLING_WINDOW")
        )
        if can_defer:
            with self._lock:
                self._pending_audit_rows.append(row)
                if len(self._pending_audit_rows) >= self._audit_flush_batch_size:
                    with self._write_tx():
                        self._flush_pending_locked()
            return

        with self._write_tx():
            self._flush_pending_locked()
            self._conn.execute(_AUDIT_INSERT_SQL, row)
            if legal_hold and not self._has_active_structured_hold_locked(ctx.call_id, now):
                lh_reason = legal_hold_reason or (
                    dec.reason_codes[0] if dec.reason_codes else "AUDIT_LEGAL_HOLD"
                )
                self._insert_legal_hold_locked(
                    ctx.call_id,
                    ctx.borrower_token,
                    str(lh_reason),
                    now,
                    ttl_sec=clean_hold_ttl,
                )
            spec = dec.crm_spec
            is_existing_lock_routing = (
                spec is not None and spec.code == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"
            )
            if (
                dec.account_locked_sqlite
                and dec.lock_transition_triggered
                and not is_existing_lock_routing
                and not self.is_account_locked(ctx.borrower_token, now_ts=now)
            ):
                reason = spec.trigger_reason if spec is not None else (
                    dec.reason_codes[0] if dec.reason_codes else "R-DISTRESS"
                )
                policy_ver = spec.policy_version if spec is not None else POLICY_VERSION
                if lock_ttl_sec is not None:
                    ttl = float(lock_ttl_sec)
                elif spec is not None and spec.soft_lock_ttl_sec is not None:
                    ttl = float(spec.soft_lock_ttl_sec)
                else:
                    ttl = DEFAULT_CLIFF_TTL_SEC if ctx.dpd_bucket >= 80 else DEFAULT_COOLOFF_TTL_SEC
                expires = now + ttl if ttl > 0 else None
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO locked_accounts (
                        borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                        reason_code, lock_mode, policy_version, confirmed_by
                    ) VALUES (?, ?, ?, ?, ?, 'SOFT_BOT_SUPPRESSION', ?, NULL)
                    """,
                    (ctx.borrower_token, now, expires, ctx.call_id, reason, policy_ver),
                )

    def record_confirmed_crm_action(
        self,
        call_id: str,
        borrower_token: str,
        endpoint: str,
        payload: dict,
        queue_tier: str,
        staged_action: str,
        confirmed_by: str,
        idempotency_key: str | None = None,
        request_hash: str | None = None,
        policy_version: str = POLICY_VERSION,
        delivery_state: str = "CONFIRMED_LOCAL",
        crm_stage_code: str | None = None,
        trigger_reason: str | None = None,
        upgrade_lock_mode: str | None = None,
        upgrade_lock_ttl_sec: float | None = None,
        place_legal_hold: bool = False,
        legal_hold_ttl_sec: float | None = None,
    ) -> tuple[dict, bool]:
        """Persist 1-click Agent/Supervisor confirmed CRM write with hash-checked idempotency."""
        clean_hold_ttl = _validate_optional_ttl(legal_hold_ttl_sec, "legal_hold_ttl_sec")
        now = time.time()
        with self._write_tx():
            self._flush_pending_locked()
            if idempotency_key is not None:
                existing = self._conn.execute(
                    f"""
                    SELECT {_CRM_EVENT_SELECT_COLS}
                    FROM confirmed_crm_events
                    WHERE idempotency_key = ?
                    LIMIT 1
                    """,
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    existing_hash = existing[10]
                    if request_hash is not None and existing_hash is not None and existing_hash != request_hash:
                        raise IdempotencyConflictError(
                            f"Idempotency key {idempotency_key!r} replayed with mismatched business-intent hash"
                        )
                    return _row_to_crm_event(existing), True

            existing_lock: tuple | None = None
            if upgrade_lock_mode is not None and upgrade_lock_ttl_sec is not None:
                existing_lock = self._conn.execute(
                    """
                    SELECT id, expires_ts_utc, resolved_by_supervisor
                    FROM locked_accounts
                    WHERE borrower_token = ? AND source_call_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (borrower_token, call_id),
                ).fetchone()
                if existing_lock is None:
                    raise LockStateConflictError(
                        f"Cannot confirm CRM lock upgrade for ({borrower_token!r}, {call_id!r}): "
                        "no active soft lock exists for this call"
                    )
                if existing_lock[2] is not None:
                    raise LockStateConflictError(
                        f"Cannot confirm CRM lock upgrade for ({borrower_token!r}, {call_id!r}): "
                        f"lock already resolved by supervisor {existing_lock[2]!r}"
                    )
                if existing_lock[1] is not None and float(existing_lock[1]) <= now:
                    raise LockStateConflictError(
                        f"Cannot confirm CRM lock upgrade for ({borrower_token!r}, {call_id!r}): "
                        "soft lock already expired"
                    )
                other_lock = self._conn.execute(
                    """
                    SELECT id, source_call_id
                    FROM locked_accounts
                    WHERE borrower_token = ?
                      AND id != ?
                      AND resolved_by_supervisor IS NULL
                      AND (expires_ts_utc IS NULL OR expires_ts_utc > ?)
                    LIMIT 1
                    """,
                    (borrower_token, int(existing_lock[0]), now),
                ).fetchone()
                if other_lock is not None:
                    raise LockStateConflictError(
                        f"Cannot confirm CRM lock upgrade for ({borrower_token!r}, {call_id!r}): "
                        f"another active lock id={other_lock[0]} from call {other_lock[1]!r} already protects this borrower"
                    )

            supersedes_event_id: int | None = None
            if trigger_reason == "R-DISTRESS":
                prev_unc = self._conn.execute(
                    """
                    SELECT id
                    FROM confirmed_crm_events
                    WHERE call_id = ?
                      AND borrower_token = ?
                      AND trigger_reason IN ('R-PERSISTENT-UNCERTAINTY', 'R-DEESCALATION-FAILED')
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (call_id, borrower_token),
                ).fetchone()
                if prev_unc is not None:
                    supersedes_event_id = int(prev_unc[0])

            payload_json = json.dumps(payload, sort_keys=True)
            cur = self._conn.execute(
                """
                INSERT INTO confirmed_crm_events (
                    ts_utc, call_id, borrower_token, endpoint, payload_json,
                    queue_tier, staged_action, confirmed_by,
                    idempotency_key, request_hash, policy_version, delivery_state,
                    crm_stage_code, trigger_reason, supersedes_event_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    call_id,
                    borrower_token,
                    endpoint,
                    payload_json,
                    queue_tier,
                    staged_action,
                    confirmed_by,
                    idempotency_key,
                    request_hash,
                    policy_version,
                    delivery_state,
                    crm_stage_code,
                    trigger_reason,
                    supersedes_event_id,
                ),
            )
            event_id = int(cur.lastrowid)

            if upgrade_lock_mode is not None and upgrade_lock_ttl_sec is not None:
                assert existing_lock is not None
                new_expires = now + float(upgrade_lock_ttl_sec) if upgrade_lock_ttl_sec > 0 else None
                upd = self._conn.execute(
                    """
                    UPDATE locked_accounts
                    SET lock_mode = ?, expires_ts_utc = ?, confirmed_by = ?, policy_version = ?
                    WHERE id = ? AND resolved_by_supervisor IS NULL
                    """,
                    (
                        upgrade_lock_mode,
                        new_expires,
                        confirmed_by,
                        policy_version,
                        int(existing_lock[0]),
                    ),
                )
                if upd.rowcount != 1:
                    raise LockStateConflictError(
                        f"Cannot confirm CRM lock upgrade for ({borrower_token!r}, {call_id!r}): "
                        "underlying lock state changed concurrently"
                    )

            if place_legal_hold and not self._has_active_structured_hold_locked(call_id, now):
                hold_reason = f"CRM_CONFIRM:{crm_stage_code or staged_action}"
                self._insert_legal_hold_locked(
                    call_id,
                    borrower_token,
                    hold_reason,
                    now,
                    ttl_sec=clean_hold_ttl,
                )

            rec = {
                "id": event_id,
                "ts_utc": now,
                "call_id": call_id,
                "borrower_token": borrower_token,
                "endpoint": endpoint,
                "payload": payload,
                "queue_tier": queue_tier,
                "staged_action": staged_action,
                "confirmed_by": confirmed_by,
                "idempotency_key": idempotency_key,
                "request_hash": request_hash,
                "policy_version": policy_version,
                "delivery_state": delivery_state,
                "crm_stage_code": crm_stage_code,
                "trigger_reason": trigger_reason,
                "attempt_count": 0,
                "next_retry_ts_utc": None,
                "last_error": None,
                "external_crm_ref": None,
                "supersedes_event_id": supersedes_event_id,
            }
            return rec, False

    def get_confirmed_crm_events(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT {_CRM_EVENT_SELECT_COLS}
                FROM confirmed_crm_events ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_crm_event(r) for r in rows]

    def get_pending_outbox_events(self, limit: int = 50, now_ts: float | None = None) -> list[dict]:
        """Return confirmed CRM outbox events eligible for external dispatch."""
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT {_CRM_EVENT_SELECT_COLS}
                FROM confirmed_crm_events
                WHERE delivery_state IN ('CONFIRMED_LOCAL', 'PENDING_OUTBOX')
                  AND (next_retry_ts_utc IS NULL OR next_retry_ts_utc <= ?)
                ORDER BY id ASC
                LIMIT ?
                """,
                (now, limit),
            ).fetchall()
        return [_row_to_crm_event(r) for r in rows]

    def claim_pending_outbox_events(
        self,
        limit: int = 50,
        lease_sec: float = 60.0,
        now_ts: float | None = None,
    ) -> list[dict]:
        """Atomically lease eligible outbox events as DISPATCHING to prevent duplicate worker sends."""
        now = time.time() if now_ts is None else float(now_ts)
        lease_until = now + max(float(lease_sec), 1.0)
        with self._write_tx():
            rows = self._conn.execute(
                f"""
                SELECT {_CRM_EVENT_SELECT_COLS}
                FROM confirmed_crm_events
                WHERE (
                    delivery_state IN ('CONFIRMED_LOCAL', 'PENDING_OUTBOX')
                    AND (next_retry_ts_utc IS NULL OR next_retry_ts_utc <= ?)
                ) OR (
                    delivery_state = 'DISPATCHING'
                    AND next_retry_ts_utc IS NOT NULL
                    AND next_retry_ts_utc <= ?
                )
                ORDER BY id ASC
                LIMIT ?
                """,
                (now, now, int(limit)),
            ).fetchall()
            if not rows:
                return []
            ids = [(lease_until, int(r[0])) for r in rows]
            self._conn.executemany(
                """
                UPDATE confirmed_crm_events
                SET delivery_state = 'DISPATCHING',
                    next_retry_ts_utc = ?
                WHERE id = ?
                """,
                ids,
            )
            claimed = []
            for r in rows:
                rec = _row_to_crm_event(r)
                rec["delivery_state"] = "DISPATCHING"
                rec["next_retry_ts_utc"] = lease_until
                claimed.append(rec)
            return claimed

    def mark_outbox_delivered(self, event_id: int, external_crm_ref: str) -> bool:
        """Mark a confirmed CRM outbox event as delivered to the downstream CRM."""
        if not isinstance(external_crm_ref, str) or not external_crm_ref.strip():
            raise ValueError("external_crm_ref must be a non-empty string")
        with self._write_tx():
            cur = self._conn.execute(
                """
                UPDATE confirmed_crm_events
                SET delivery_state = 'DELIVERED',
                    external_crm_ref = ?,
                    last_error = NULL,
                    next_retry_ts_utc = NULL
                WHERE id = ?
                """,
                (external_crm_ref.strip(), int(event_id)),
            )
            return cur.rowcount > 0

    def mark_outbox_failed(
        self,
        event_id: int,
        error_msg: str,
        retry_delay_sec: float = 30.0,
        max_attempts: int = 5,
        now_ts: float | None = None,
        permanent: bool = False,
    ) -> str:
        """Record a downstream CRM delivery failure and schedule retry or DEAD_LETTER."""
        now = time.time() if now_ts is None else float(now_ts)
        with self._write_tx():
            row = self._conn.execute(
                "SELECT attempt_count FROM confirmed_crm_events WHERE id = ?",
                (int(event_id),),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown confirmed_crm_events id={event_id}")
            new_attempts = int(row[0] or 0) + 1
            if permanent or new_attempts >= max(int(max_attempts), 1):
                new_state = "DEAD_LETTER"
                next_retry = None
            else:
                new_state = "PENDING_OUTBOX"
                next_retry = now + max(float(retry_delay_sec), 0.0)
            self._conn.execute(
                """
                UPDATE confirmed_crm_events
                SET delivery_state = ?,
                    attempt_count = ?,
                    next_retry_ts_utc = ?,
                    last_error = ?
                WHERE id = ?
                """,
                (new_state, new_attempts, next_retry, str(error_msg), int(event_id)),
            )
            return new_state

    def record_agent_dispute(
        self,
        call_id: str,
        borrower_token: str,
        dispute_reason: str,
        cleared_uncertainty_hold: bool = False,
        disputed_reason: str | None = None,
        disputed_by: str | None = None,
    ) -> None:
        """Logs R-AGENT-DISPUTE for supervisor QA without unlatching calls or distress locks."""
        with self._write_tx():
            self._flush_pending_locked()
            self._conn.execute(
                """
                INSERT INTO agent_disputes (
                    ts_utc, call_id, borrower_token, dispute_reason,
                    cleared_uncertainty_hold, disputed_reason, disputed_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    call_id,
                    borrower_token,
                    dispute_reason,
                    int(cleared_uncertainty_hold),
                    disputed_reason,
                    disputed_by,
                ),
            )

    def supervisor_resolve_lock(self, borrower_token: str, supervisor_id: str) -> bool:
        """Soft-resolve active cross-call locks via UPDATE (never DELETE, preserving Probe G collision)."""
        if not isinstance(supervisor_id, str) or not supervisor_id.strip():
            raise ValueError("supervisor_id must be a non-empty string")
        with self._write_tx():
            self._flush_pending_locked()
            cur = self._conn.execute(
                """
                UPDATE locked_accounts
                SET resolved_by_supervisor = ?, resolved_ts_utc = ?
                WHERE borrower_token = ? AND resolved_by_supervisor IS NULL
                """,
                (supervisor_id.strip(), time.time(), borrower_token),
            )
            return cur.rowcount > 0

    def erase_call(self, call_id: str, now_ts: float | None = None) -> dict[str, int]:
        """DPDP `/erase` endpoint: deletes eligible call rows across tables while respecting legal holds."""
        with self._write_tx():
            self._flush_pending_locked()
            now = time.time() if now_ts is None else float(now_ts)
            if self._is_call_held_locked(call_id, now):
                total_call_rows = self._conn.execute(
                    "SELECT COUNT(*) FROM audit_logs WHERE call_id = ?",
                    (call_id,),
                ).fetchone()[0]
                if total_call_rows == 0:
                    total_call_rows = self._conn.execute(
                        "SELECT COUNT(*) FROM confirmed_crm_events WHERE call_id = ?",
                        (call_id,),
                    ).fetchone()[0] or 1
                return {"deleted_rows": 0, "retained_legal_hold": int(total_call_rows)}
            cur = self._conn.execute(
                "DELETE FROM audit_logs WHERE call_id = ?",
                (call_id,),
            )
            self._conn.execute("DELETE FROM agent_disputes WHERE call_id = ?", (call_id,))
            self._conn.execute("DELETE FROM confirmed_crm_events WHERE call_id = ?", (call_id,))
            self._conn.execute(
                """
                DELETE FROM locked_accounts
                WHERE source_call_id = ?
                  AND (resolved_by_supervisor IS NOT NULL OR (expires_ts_utc IS NOT NULL AND expires_ts_utc <= ?))
                """,
                (call_id, now),
            )
            self._conn.execute(
                "DELETE FROM locked_accounts_migration_archive WHERE source_call_id = ?",
                (call_id,),
            )
            self._conn.execute(
                """
                DELETE FROM call_legal_holds
                WHERE call_id = ?
                  AND (released_ts_utc IS NOT NULL OR (expires_ts_utc IS NOT NULL AND expires_ts_utc <= ?))
                """,
                (call_id, now),
            )
            return {"deleted_rows": int(cur.rowcount), "retained_legal_hold": 0}

    def erase_borrower(self, borrower_token: str, now_ts: float | None = None) -> dict[str, int]:
        """DPDP Data Principal erasure respecting per-call compliance retention symmetrically."""
        with self._write_tx():
            self._flush_pending_locked()
            now = time.time() if now_ts is None else float(now_ts)
            held_call_ids = self._held_call_ids_for_borrower_locked(borrower_token, now)
            if not held_call_ids:
                held = 0
                cur_logs = self._conn.execute(
                    "DELETE FROM audit_logs WHERE borrower_token = ?",
                    (borrower_token,),
                )
                cur_disp = self._conn.execute(
                    "DELETE FROM agent_disputes WHERE borrower_token = ?",
                    (borrower_token,),
                )
                cur_crm = self._conn.execute(
                    "DELETE FROM confirmed_crm_events WHERE borrower_token = ?",
                    (borrower_token,),
                )
                cur_locks = self._conn.execute(
                    """
                    DELETE FROM locked_accounts
                    WHERE borrower_token = ?
                      AND (resolved_by_supervisor IS NOT NULL OR (expires_ts_utc IS NOT NULL AND expires_ts_utc <= ?))
                    """,
                    (borrower_token, now),
                )
                cur_arch = self._conn.execute(
                    "DELETE FROM locked_accounts_migration_archive WHERE borrower_token = ?",
                    (borrower_token,),
                )
                self._conn.execute(
                    "DELETE FROM call_legal_holds WHERE borrower_token = ?",
                    (borrower_token,),
                )
            else:
                placeholders = ",".join("?" for _ in held_call_ids)
                params = (borrower_token, *held_call_ids)
                cur_logs = self._conn.execute(
                    f"DELETE FROM audit_logs WHERE borrower_token = ? AND call_id NOT IN ({placeholders})",
                    params,
                )
                audit_held = self._conn.execute(
                    f"SELECT COUNT(*) FROM audit_logs WHERE borrower_token = ? AND call_id IN ({placeholders})",
                    params,
                ).fetchone()[0]
                held = int(audit_held) if audit_held > 0 else len(held_call_ids)
                cur_disp = self._conn.execute(
                    f"DELETE FROM agent_disputes WHERE borrower_token = ? AND call_id NOT IN ({placeholders})",
                    params,
                )
                cur_crm = self._conn.execute(
                    f"DELETE FROM confirmed_crm_events WHERE borrower_token = ? AND call_id NOT IN ({placeholders})",
                    params,
                )
                cur_locks = self._conn.execute(
                    f"DELETE FROM locked_accounts WHERE borrower_token = ? "
                    f"AND (source_call_id IS NULL OR source_call_id NOT IN ({placeholders})) "
                    f"AND (resolved_by_supervisor IS NOT NULL OR (expires_ts_utc IS NOT NULL AND expires_ts_utc <= ?))",
                    (*params, now),
                )
                cur_arch = self._conn.execute(
                    f"DELETE FROM locked_accounts_migration_archive WHERE borrower_token = ? "
                    f"AND (source_call_id IS NULL OR source_call_id NOT IN ({placeholders}))",
                    params,
                )
                self._conn.execute(
                    f"DELETE FROM call_legal_holds WHERE borrower_token = ? "
                    f"AND call_id NOT IN ({placeholders}) "
                    f"AND (released_ts_utc IS NOT NULL OR (expires_ts_utc IS NOT NULL AND expires_ts_utc <= ?))",
                    (*params, now),
                )
            return {
                "deleted_audit_rows": int(cur_logs.rowcount),
                "deleted_dispute_rows": int(cur_disp.rowcount),
                "deleted_crm_rows": int(cur_crm.rowcount),
                "deleted_lock_rows": int(cur_locks.rowcount),
                "deleted_archive_rows": int(cur_arch.rowcount),
                "retained_legal_hold": int(held),
            }

    def get_recent_logs(self, limit: int = 20) -> list[dict]:
        self.flush_audit_buffer()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts_utc, call_id, borrower_token, model_version, action, reason_codes, queue_tier,
                       latched_in_call, account_locked, legal_hold
                FROM audit_logs ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "ts_utc": r[0],
                "call_id": r[1],
                "borrower_token": r[2],
                "model_version": r[3],
                "action": r[4],
                "reason_codes": json.loads(r[5]),
                "queue_tier": r[6],
                "latched_in_call": bool(r[7]),
                "account_locked": bool(r[8]),
                "legal_hold": bool(r[9]),
            }
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            try:
                self.flush_audit_buffer()
            finally:
                self._conn.close()
