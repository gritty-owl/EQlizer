"""SQLite WAL DPDP Audit Store & Cross-Call Protection Lock for EQlizer v3.1.

Privacy & Governance Rules:
- Zero audio or transcript fields exist anywhere in the schema.
- Cross-call account locks (`locked_accounts`) persist ONLY for R-DISTRESS (with explicit
  DPD-aware TTL expiry and append-only audit history so repeat distress after supervisor
  resolution ALWAYS re-locks cleanly). NEVER for R-PERSISTENT-UNCERTAINTY, R-CORRUPT-STATE,
  or R-DEESCALATION-FAILED.
- `/erase` respects `legal_hold` (aligning with DPDP Rule 8 log retention & RBI records)
  and cleans non-held records across audit_logs, agent_disputes, and confirmed_crm_events;
  `erase_borrower()` supports full Data Principal erasure rights.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from runtime.schemas import GateContext, GateDecision

DEFAULT_COOLOFF_TTL_SEC: float = 7.0 * 86_400.0   # 7-day cooling-off lock (DPD < 80)
DEFAULT_CLIFF_TTL_SEC: float = 24.0 * 3_600.0     # 24-hour senior callback lock (DPD >= 80)


class DPDPAuditStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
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
                resolved_by_supervisor TEXT DEFAULT NULL,
                resolved_ts_utc REAL DEFAULT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_locked_accounts_token
                ON locked_accounts (borrower_token, resolved_by_supervisor);

            CREATE TABLE IF NOT EXISTS agent_disputes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc REAL NOT NULL,
                call_id TEXT NOT NULL,
                borrower_token TEXT NOT NULL,
                dispute_reason TEXT NOT NULL,
                cleared_uncertainty_hold INTEGER NOT NULL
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
                confirmed_by TEXT NOT NULL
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
        self._conn.commit()

    def get_active_lock(self, borrower_token: str, now_ts: float | None = None) -> dict | None:
        """Return the active (unresolved & unexpired) cross-call lock record, or None."""
        now = time.time() if now_ts is None else float(now_ts)
        row = self._conn.execute(
            """
            SELECT id, borrower_token, locked_ts_utc, expires_ts_utc, source_call_id, reason_code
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
        }

    def is_account_locked(self, borrower_token: str, now_ts: float | None = None) -> bool:
        return self.get_active_lock(borrower_token, now_ts=now_ts) is not None

    def log_decision(
        self,
        ctx: GateContext,
        dec: GateDecision,
        model_version: str = "eqlizer-v3.1",
        legal_hold: bool = False,
        lock_ttl_sec: float | None = None,
    ) -> None:
        now = time.time()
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
        if dec.account_locked_sqlite and not self.is_account_locked(ctx.borrower_token, now_ts=now):
            reason = dec.reason_codes[0] if dec.reason_codes else "R-DISTRESS"
            ttl = (
                lock_ttl_sec
                if lock_ttl_sec is not None
                else (DEFAULT_CLIFF_TTL_SEC if ctx.dpd_bucket >= 80 else DEFAULT_COOLOFF_TTL_SEC)
            )
            expires = now + float(ttl) if ttl > 0 else None
            self._conn.execute(
                """
                INSERT INTO locked_accounts (
                    borrower_token, locked_ts_utc, expires_ts_utc, source_call_id, reason_code
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (ctx.borrower_token, now, expires, ctx.call_id, reason),
            )
        self._conn.commit()

    def record_confirmed_crm_action(
        self,
        call_id: str,
        borrower_token: str,
        endpoint: str,
        payload: dict,
        queue_tier: str,
        staged_action: str,
        confirmed_by: str,
    ) -> None:
        """Persist 1-click Agent/Supervisor confirmed CRM write into SQLite audit trail."""
        self._conn.execute(
            """
            INSERT INTO confirmed_crm_events (
                ts_utc, call_id, borrower_token, endpoint, payload_json,
                queue_tier, staged_action, confirmed_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                call_id,
                borrower_token,
                endpoint,
                json.dumps(payload),
                queue_tier,
                staged_action,
                confirmed_by,
            ),
        )
        self._conn.commit()

    def get_confirmed_crm_events(self, limit: int = 20) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT ts_utc, call_id, borrower_token, endpoint, payload_json,
                   queue_tier, staged_action, confirmed_by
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
            }
            for r in rows
        ]

    def record_agent_dispute(
        self,
        call_id: str,
        borrower_token: str,
        dispute_reason: str,
        cleared_uncertainty_hold: bool = False,
    ) -> None:
        """Logs R-AGENT-DISPUTE for supervisor QA without unlatching cross-call distress locks."""
        self._conn.execute(
            """
            INSERT INTO agent_disputes (
                ts_utc, call_id, borrower_token, dispute_reason, cleared_uncertainty_hold
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (time.time(), call_id, borrower_token, dispute_reason, int(cleared_uncertainty_hold)),
        )
        self._conn.commit()

    def supervisor_resolve_lock(self, borrower_token: str, supervisor_id: str) -> bool:
        cur = self._conn.execute(
            """
            UPDATE locked_accounts
            SET resolved_by_supervisor = ?, resolved_ts_utc = ?
            WHERE borrower_token = ? AND resolved_by_supervisor IS NULL
            """,
            (supervisor_id, time.time(), borrower_token),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def erase_call(self, call_id: str) -> dict[str, int]:
        """DPDP `/erase` endpoint: deletes eligible call rows across tables while respecting `legal_hold`."""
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
        self._conn.commit()
        return {"deleted_rows": int(cur.rowcount), "retained_legal_hold": int(held)}

    def erase_borrower(self, borrower_token: str) -> dict[str, int]:
        """DPDP Data Principal erasure across all tables for a borrower_token, respecting legal_hold."""
        held = self._conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE borrower_token = ? AND legal_hold = 1",
            (borrower_token,),
        ).fetchone()[0]
        cur_logs = self._conn.execute(
            "DELETE FROM audit_logs WHERE borrower_token = ? AND legal_hold = 0",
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
        # Retain active unresolved distress lock if under legal_hold; otherwise erase lock history
        if held == 0:
            cur_locks = self._conn.execute(
                "DELETE FROM locked_accounts WHERE borrower_token = ?",
                (borrower_token,),
            )
        else:
            cur_locks = self._conn.execute(
                "DELETE FROM locked_accounts WHERE borrower_token = ? AND resolved_by_supervisor IS NOT NULL",
                (borrower_token,),
            )
        self._conn.commit()
        return {
            "deleted_audit_rows": int(cur_logs.rowcount),
            "deleted_dispute_rows": int(cur_disp.rowcount),
            "deleted_crm_rows": int(cur_crm.rowcount),
            "deleted_lock_rows": int(cur_locks.rowcount),
            "retained_legal_hold": int(held),
        }

    def get_recent_logs(self, limit: int = 20) -> list[dict]:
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
        self._conn.close()
