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
from runtime.schemas import GateContext, GateDecision, IdempotencyConflictError

# Fallback lock TTLs when crm_spec is omitted
DEFAULT_COOLOFF_TTL_SEC: float = 7.0 * 86_400.0
DEFAULT_CLIFF_TTL_SEC: float = 24.0 * 3_600.0


def _add_column_if_missing(conn: sqlite3.Connection, table: str, col: str, ddl_type: str) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()}
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl_type};")


class DPDPAuditStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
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

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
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

                CREATE INDEX IF NOT EXISTS idx_locked_accounts_token
                    ON locked_accounts (borrower_token, resolved_by_supervisor);

                CREATE TABLE IF NOT EXISTS agent_disputes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    call_id TEXT NOT NULL,
                    borrower_token TEXT NOT NULL,
                    dispute_reason TEXT NOT NULL,
                    cleared_uncertainty_hold INTEGER NOT NULL,
                    disputed_reason TEXT DEFAULT NULL
                );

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
                    trigger_reason TEXT DEFAULT NULL
                );
                """
            )
            # Safe forward migration if opening an older demo DB whose locked_accounts lacked id/expires_ts_utc
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(locked_accounts);").fetchall()}
            if "id" not in cols:
                self._conn.executescript(
                    """
                    ALTER TABLE locked_accounts RENAME TO locked_accounts_legacy;
                    CREATE TABLE locked_accounts (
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
                    INSERT INTO locked_accounts (
                        borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                        reason_code, resolved_by_supervisor, resolved_ts_utc
                    )
                    SELECT borrower_token, locked_ts_utc, NULL, source_call_id,
                           reason_code, resolved_by_supervisor, resolved_ts_utc
                    FROM locked_accounts_legacy;
                    DROP TABLE locked_accounts_legacy;
                    CREATE INDEX IF NOT EXISTS idx_locked_accounts_token
                        ON locked_accounts (borrower_token, resolved_by_supervisor);
                    """
                )

            with self._write_tx():
                # Add missing columns to existing demo DB tables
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

                _add_column_if_missing(self._conn, "agent_disputes", "disputed_reason", "TEXT DEFAULT NULL")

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

    def log_decision(
        self,
        ctx: GateContext,
        dec: GateDecision,
        model_version: str = "eqlizer-v3.3",
        legal_hold: bool = False,
        lock_ttl_sec: float | None = None,
    ) -> None:
        now = time.time()
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO audit_logs (
                    ts_utc, call_id, borrower_token, loan_type, notice_version_id,
                    consent_affect, model_version, action, reason_codes, queue_tier,
                    latched_in_call, account_locked, legal_hold
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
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
                ),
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
    ) -> tuple[dict, bool]:
        """Persist 1-click Agent/Supervisor confirmed CRM write with hash-checked idempotency."""
        now = time.time()
        with self._write_tx():
            if idempotency_key is not None:
                existing = self._conn.execute(
                    """
                    SELECT ts_utc, call_id, borrower_token, endpoint, payload_json, queue_tier,
                           staged_action, confirmed_by, idempotency_key, request_hash,
                           policy_version, delivery_state, crm_stage_code, trigger_reason
                    FROM confirmed_crm_events
                    WHERE idempotency_key = ?
                    LIMIT 1
                    """,
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    existing_hash = existing[9]
                    if request_hash is not None and existing_hash is not None and existing_hash != request_hash:
                        raise IdempotencyConflictError(
                            f"Idempotency key {idempotency_key!r} replayed with mismatched business-intent hash"
                        )
                    rec = {
                        "ts_utc": float(existing[0]),
                        "call_id": existing[1],
                        "borrower_token": existing[2],
                        "endpoint": existing[3],
                        "payload": json.loads(existing[4]),
                        "queue_tier": existing[5],
                        "staged_action": existing[6],
                        "confirmed_by": existing[7],
                        "idempotency_key": existing[8],
                        "request_hash": existing[9],
                        "policy_version": existing[10],
                        "delivery_state": existing[11],
                        "crm_stage_code": existing[12],
                        "trigger_reason": existing[13],
                    }
                    return rec, True

            payload_json = json.dumps(payload, sort_keys=True)
            self._conn.execute(
                """
                INSERT INTO confirmed_crm_events (
                    ts_utc, call_id, borrower_token, endpoint, payload_json,
                    queue_tier, staged_action, confirmed_by,
                    idempotency_key, request_hash, policy_version, delivery_state,
                    crm_stage_code, trigger_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ),
            )

            if upgrade_lock_mode is not None and upgrade_lock_ttl_sec is not None:
                new_expires = now + float(upgrade_lock_ttl_sec) if upgrade_lock_ttl_sec > 0 else None
                cur = self._conn.execute(
                    """
                    UPDATE locked_accounts
                    SET lock_mode = ?, expires_ts_utc = ?, confirmed_by = ?, policy_version = ?
                    WHERE borrower_token = ? AND source_call_id = ? AND resolved_by_supervisor IS NULL
                    """,
                    (upgrade_lock_mode, new_expires, confirmed_by, policy_version, borrower_token, call_id),
                )
                if cur.rowcount == 0:
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO locked_accounts (
                            borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                            reason_code, lock_mode, policy_version, confirmed_by
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            borrower_token,
                            now,
                            new_expires,
                            call_id,
                            trigger_reason or "R-DISTRESS",
                            upgrade_lock_mode,
                            policy_version,
                            confirmed_by,
                        ),
                    )

            rec = {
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
            }
            return rec, False

    def get_confirmed_crm_events(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts_utc, call_id, borrower_token, endpoint, payload_json,
                       queue_tier, staged_action, confirmed_by, idempotency_key,
                       request_hash, policy_version, delivery_state, crm_stage_code, trigger_reason
                FROM confirmed_crm_events ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "ts_utc": float(r[0]),
                "call_id": r[1],
                "borrower_token": r[2],
                "endpoint": r[3],
                "payload": json.loads(r[4]),
                "queue_tier": r[5],
                "staged_action": r[6],
                "confirmed_by": r[7],
                "idempotency_key": r[8],
                "request_hash": r[9],
                "policy_version": r[10],
                "delivery_state": r[11],
                "crm_stage_code": r[12],
                "trigger_reason": r[13],
            }
            for r in rows
        ]

    def record_agent_dispute(
        self,
        call_id: str,
        borrower_token: str,
        dispute_reason: str,
        cleared_uncertainty_hold: bool = False,
        disputed_reason: str | None = None,
    ) -> None:
        """Logs R-AGENT-DISPUTE for supervisor QA without unlatching calls or distress locks."""
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO agent_disputes (
                    ts_utc, call_id, borrower_token, dispute_reason,
                    cleared_uncertainty_hold, disputed_reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    call_id,
                    borrower_token,
                    dispute_reason,
                    int(cleared_uncertainty_hold),
                    disputed_reason,
                ),
            )

    def supervisor_resolve_lock(self, borrower_token: str, supervisor_id: str) -> bool:
        """Soft-resolve active cross-call locks via UPDATE (never DELETE, preserving Probe G collision)."""
        if not isinstance(supervisor_id, str) or not supervisor_id.strip():
            raise ValueError("supervisor_id must be a non-empty string")
        with self._write_tx():
            cur = self._conn.execute(
                """
                UPDATE locked_accounts
                SET resolved_by_supervisor = ?, resolved_ts_utc = ?
                WHERE borrower_token = ? AND resolved_by_supervisor IS NULL
                """,
                (supervisor_id.strip(), time.time(), borrower_token),
            )
            return cur.rowcount > 0

    def erase_call(self, call_id: str) -> dict[str, int]:
        """DPDP `/erase` endpoint: deletes eligible call rows across tables while respecting `legal_hold`."""
        with self._write_tx():
            held = self._conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE call_id = ? AND legal_hold = 1",
                (call_id,),
            ).fetchone()[0]
            cur = self._conn.execute(
                "DELETE FROM audit_logs WHERE call_id = ? AND legal_hold = 0",
                (call_id,),
            )
            if held == 0:
                self._conn.execute("DELETE FROM agent_disputes WHERE call_id = ?", (call_id,))
                self._conn.execute("DELETE FROM confirmed_crm_events WHERE call_id = ?", (call_id,))
                self._conn.execute(
                    "DELETE FROM locked_accounts WHERE source_call_id = ? AND resolved_by_supervisor IS NOT NULL",
                    (call_id,),
                )
            return {"deleted_rows": int(cur.rowcount), "retained_legal_hold": int(held)}

    def erase_borrower(self, borrower_token: str) -> dict[str, int]:
        """DPDP Data Principal erasure respecting per-call compliance retention symmetrically."""
        with self._write_tx():
            held = self._conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE borrower_token = ? AND legal_hold = 1",
                (borrower_token,),
            ).fetchone()[0]
            held_call_ids = [
                r[0]
                for r in self._conn.execute(
                    "SELECT DISTINCT call_id FROM audit_logs WHERE borrower_token = ? AND legal_hold = 1",
                    (borrower_token,),
                ).fetchall()
            ]
            cur_logs = self._conn.execute(
                "DELETE FROM audit_logs WHERE borrower_token = ? AND legal_hold = 0",
                (borrower_token,),
            )
            if not held_call_ids:
                cur_disp = self._conn.execute(
                    "DELETE FROM agent_disputes WHERE borrower_token = ?",
                    (borrower_token,),
                )
                cur_crm = self._conn.execute(
                    "DELETE FROM confirmed_crm_events WHERE borrower_token = ?",
                    (borrower_token,),
                )
                cur_locks = self._conn.execute(
                    "DELETE FROM locked_accounts WHERE borrower_token = ?",
                    (borrower_token,),
                )
            else:
                placeholders = ",".join("?" for _ in held_call_ids)
                params = (borrower_token, *held_call_ids)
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
                    f"AND source_call_id NOT IN ({placeholders}) AND resolved_by_supervisor IS NOT NULL",
                    params,
                )
            return {
                "deleted_audit_rows": int(cur_logs.rowcount),
                "deleted_dispute_rows": int(cur_disp.rowcount),
                "deleted_crm_rows": int(cur_crm.rowcount),
                "deleted_lock_rows": int(cur_locks.rowcount),
                "retained_legal_hold": int(held),
            }

    def get_recent_logs(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts_utc, call_id, borrower_token, action, reason_codes, queue_tier,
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
                "action": r[3],
                "reason_codes": json.loads(r[4]),
                "queue_tier": r[5],
                "latched_in_call": bool(r[6]),
                "account_locked": bool(r[7]),
                "legal_hold": bool(r[8]),
            }
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
