"""SQLite WAL DPDP Audit Store & Cross-Call Protection Lock for EQlizer v3.1.

Privacy & Governance Rules:
- Zero audio or transcript fields exist anywhere in the schema.
- Cross-call account locks (`locked_accounts`) persist ONLY for R-DISTRESS,
  R-CORRUPT-STATE, and R-DEESCALATION-FAILED — NEVER for R-PERSISTENT-UNCERTAINTY.
- `/erase` respects `legal_hold` (aligning with DPDP Rule 8 log retention & RBI records).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from runtime.schemas import GateContext, GateDecision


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
                borrower_token TEXT PRIMARY KEY,
                locked_ts_utc REAL NOT NULL,
                source_call_id TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                resolved_by_supervisor TEXT DEFAULT NULL,
                resolved_ts_utc REAL DEFAULT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_disputes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc REAL NOT NULL,
                call_id TEXT NOT NULL,
                borrower_token TEXT NOT NULL,
                dispute_reason TEXT NOT NULL,
                cleared_uncertainty_hold INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    def is_account_locked(self, borrower_token: str) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM locked_accounts
            WHERE borrower_token = ? AND resolved_by_supervisor IS NULL
            """,
            (borrower_token,),
        ).fetchone()
        return row is not None

    def log_decision(
        self,
        ctx: GateContext,
        dec: GateDecision,
        model_version: str = "eqlizer-v3.1",
        legal_hold: bool = False,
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
        if dec.account_locked_sqlite:
            reason = dec.reason_codes[0] if dec.reason_codes else "R-DISTRESS"
            self._conn.execute(
                """
                INSERT OR IGNORE INTO locked_accounts (
                    borrower_token, locked_ts_utc, source_call_id, reason_code
                ) VALUES (?, ?, ?, ?)
                """,
                (ctx.borrower_token, now, ctx.call_id, reason),
            )
        self._conn.commit()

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
        """DPDP `/erase` endpoint: deletes eligible audit rows while respecting `legal_hold`."""
        held = self._conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE call_id = ? AND legal_hold = 1",
            (call_id,),
        ).fetchone()[0]
        cur = self._conn.execute(
            "DELETE FROM audit_logs WHERE call_id = ? AND legal_hold = 0",
            (call_id,),
        )
        self._conn.commit()
        return {"deleted_rows": int(cur.rowcount), "retained_legal_hold": int(held)}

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
