"""SQLite WAL database persistence layer for Frontier Labeler."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import get_settings
from app.models.schemas import (
    AppliedLabelRecord,
    DeadLetterRecord,
    DisagreementRecord,
    ExemplarRecord,
    GuidelineChunk,
    QuarantinedSegment,
    ReviewTicket,
    TraceSpan,
    WorkedExampleRow,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe SQLite WAL database manager."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = db_path or get_settings().sqlite_db_path
        self.db_path = str(resolved)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS programs (
                    program_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    active_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS guideline_versions (
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    raw_markdown TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (program_id, guideline_version)
                );

                CREATE TABLE IF NOT EXISTS guideline_chunks (
                    chunk_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    section_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    chunk_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    forbidden_labels_json TEXT NOT NULL,
                    forbidden_patterns_json TEXT NOT NULL,
                    worked_examples_json TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    PRIMARY KEY (program_id, guideline_version, chunk_id)
                );

                CREATE TABLE IF NOT EXISTS quarantined_segments (
                    segment_id TEXT PRIMARY KEY,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    source_line INTEGER NOT NULL,
                    raw_text TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    matched_pattern TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS items (
                    item_id TEXT PRIMARY KEY,
                    program_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    title TEXT NOT NULL,
                    raw_payload_json TEXT NOT NULL,
                    expected_gold_label TEXT,
                    expected_gold_chunk_id TEXT,
                    expected_escalate INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preprocess_cache (
                    cache_key TEXT PRIMARY KEY,
                    program_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS applied_labels (
                    label_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    label TEXT NOT NULL,
                    guideline_chunk_id TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    reasoning TEXT NOT NULL,
                    model_tier TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (item_id, guideline_version)
                );

                CREATE TABLE IF NOT EXISTS review_tickets (
                    ticket_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    review_type TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    proposed_label TEXT,
                    proposed_chunk_id TEXT,
                    confidence REAL DEFAULT 0.0,
                    reasoning TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewer_final_label TEXT,
                    reviewer_reasoning TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    PRIMARY KEY (item_id, guideline_version, reason_code)
                );

                CREATE TABLE IF NOT EXISTS dead_letter_queue (
                    dlq_id TEXT PRIMARY KEY,
                    item_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    retry_attempts INTEGER NOT NULL,
                    error_type TEXT NOT NULL,
                    error_message TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS exemplars (
                    exemplar_id TEXT PRIMARY KEY,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    guideline_chunk_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    input_summary TEXT NOT NULL,
                    confirmed_label TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS disagreements (
                    disagreement_id TEXT PRIMARY KEY,
                    item_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    guideline_chunk_id TEXT NOT NULL,
                    section_key TEXT NOT NULL,
                    system_label TEXT NOT NULL,
                    final_label TEXT NOT NULL,
                    reviewer_reasoning TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routing_overrides (
                    program_id TEXT NOT NULL,
                    label_category TEXT NOT NULL,
                    force_tier TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (program_id, label_category)
                );

                CREATE TABLE IF NOT EXISTS prefix_cache_events (
                    event_id TEXT PRIMARY KEY,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    prefix_hash TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    prefix_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trace_spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    item_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    component TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_id TEXT PRIMARY KEY,
                    program_id TEXT NOT NULL,
                    guideline_version TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # --- Programs & Guidelines ---

    def upsert_program(
        self,
        program_id: str,
        name: str,
        description: str,
        active_version: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO programs (program_id, name, description, active_version, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(program_id) DO UPDATE SET
                    name=excluded.name,
                    description=excluded.description,
                    active_version=excluded.active_version
                """,
                (program_id, name, description, active_version, utc_now_iso()),
            )

    def get_program(self, program_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM programs WHERE program_id = ?",
                (program_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_programs(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM programs ORDER BY program_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def save_guideline_version(
        self,
        program_id: str,
        guideline_version: str,
        raw_markdown: str,
        chunks: list[GuidelineChunk],
        quarantined: list[QuarantinedSegment],
        set_active: bool = True,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO guideline_versions (program_id, guideline_version, raw_markdown, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(program_id, guideline_version) DO UPDATE SET
                    raw_markdown=excluded.raw_markdown,
                    created_at=excluded.created_at
                """,
                (program_id, guideline_version, raw_markdown, now),
            )
            conn.execute(
                "DELETE FROM guideline_chunks WHERE program_id = ? AND guideline_version = ?",
                (program_id, guideline_version),
            )
            conn.execute(
                "DELETE FROM quarantined_segments WHERE program_id = ? AND guideline_version = ?",
                (program_id, guideline_version),
            )
            for chunk in chunks:
                conn.execute(
                    """
                    INSERT INTO guideline_chunks (
                        chunk_id, program_id, guideline_version, section_key, title,
                        chunk_type, content, keywords_json, forbidden_labels_json,
                        forbidden_patterns_json, worked_examples_json, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.program_id,
                        chunk.guideline_version,
                        chunk.section_key,
                        chunk.title,
                        chunk.chunk_type,
                        chunk.content,
                        json.dumps(chunk.keywords),
                        json.dumps(chunk.forbidden_labels),
                        json.dumps(chunk.forbidden_patterns),
                        json.dumps([w.model_dump() for w in chunk.worked_examples]),
                        chunk.content_hash,
                    ),
                )
            for q in quarantined:
                conn.execute(
                    """
                    INSERT INTO quarantined_segments (
                        segment_id, program_id, guideline_version, source_line,
                        raw_text, reason, matched_pattern, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        q.segment_id,
                        q.program_id,
                        q.guideline_version,
                        q.source_line,
                        q.raw_text,
                        q.reason,
                        q.matched_pattern,
                        now,
                    ),
                )
            if set_active:
                conn.execute(
                    "UPDATE programs SET active_version = ? WHERE program_id = ?",
                    (guideline_version, program_id),
                )

    def list_guideline_versions(self, program_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT program_id, guideline_version, raw_markdown, created_at
                FROM guideline_versions
                WHERE program_id = ?
                ORDER BY guideline_version ASC
                """,
                (program_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_guideline_chunks(
        self, program_id: str, guideline_version: str
    ) -> list[GuidelineChunk]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM guideline_chunks
                WHERE program_id = ? AND guideline_version = ?
                ORDER BY section_key ASC, chunk_id ASC
                """,
                (program_id, guideline_version),
            ).fetchall()
            chunks: list[GuidelineChunk] = []
            for r in rows:
                chunks.append(
                    GuidelineChunk(
                        chunk_id=r["chunk_id"],
                        program_id=r["program_id"],
                        guideline_version=r["guideline_version"],
                        section_key=r["section_key"],
                        title=r["title"],
                        chunk_type=r["chunk_type"],
                        content=r["content"],
                        keywords=json.loads(r["keywords_json"]),
                        forbidden_labels=json.loads(r["forbidden_labels_json"]),
                        forbidden_patterns=json.loads(r["forbidden_patterns_json"]),
                        worked_examples=[
                            WorkedExampleRow(**w)
                            for w in json.loads(r["worked_examples_json"])
                        ],
                        content_hash=r["content_hash"],
                    )
                )
            return chunks

    def get_chunk_by_id(
        self, program_id: str, guideline_version: str, chunk_id: str
    ) -> GuidelineChunk | None:
        chunks = self.get_guideline_chunks(program_id, guideline_version)
        for c in chunks:
            if c.chunk_id == chunk_id:
                return c
        return None

    def get_quarantined_segments(
        self, program_id: str, guideline_version: str | None = None
    ) -> list[QuarantinedSegment]:
        with self.connect() as conn:
            if guideline_version:
                rows = conn.execute(
                    """
                    SELECT * FROM quarantined_segments
                    WHERE program_id = ? AND guideline_version = ?
                    ORDER BY source_line ASC
                    """,
                    (program_id, guideline_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM quarantined_segments
                    WHERE program_id = ?
                    ORDER BY guideline_version ASC, source_line ASC
                    """,
                    (program_id,),
                ).fetchall()
            return [
                QuarantinedSegment(
                    segment_id=r["segment_id"],
                    program_id=r["program_id"],
                    guideline_version=r["guideline_version"],
                    source_line=r["source_line"],
                    raw_text=r["raw_text"],
                    reason=r["reason"],
                    matched_pattern=r["matched_pattern"],
                )
                for r in rows
            ]

    # --- Items & Assets ---

    def upsert_item(
        self,
        item_id: str,
        program_id: str,
        asset_id: str,
        modality: str,
        title: str,
        raw_payload: dict[str, Any],
        expected_gold_label: str | None = None,
        expected_gold_chunk_id: str | None = None,
        expected_escalate: bool = False,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO items (
                    item_id, program_id, asset_id, modality, title,
                    raw_payload_json, expected_gold_label, expected_gold_chunk_id,
                    expected_escalate, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    program_id=excluded.program_id,
                    asset_id=excluded.asset_id,
                    modality=excluded.modality,
                    title=excluded.title,
                    raw_payload_json=excluded.raw_payload_json,
                    expected_gold_label=excluded.expected_gold_label,
                    expected_gold_chunk_id=excluded.expected_gold_chunk_id,
                    expected_escalate=excluded.expected_escalate
                """,
                (
                    item_id,
                    program_id,
                    asset_id,
                    modality,
                    title,
                    json.dumps(raw_payload),
                    expected_gold_label,
                    expected_gold_chunk_id,
                    1 if expected_escalate else 0,
                    utc_now_iso(),
                ),
            )

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM items WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            data["raw_payload"] = json.loads(data["raw_payload_json"])
            data["expected_escalate"] = bool(data["expected_escalate"])
            return data

    def get_item_by_asset(
        self, program_id: str, asset_id: str
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM items WHERE program_id = ? AND asset_id = ?",
                (program_id, asset_id),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            data["raw_payload"] = json.loads(data["raw_payload_json"])
            data["expected_escalate"] = bool(data["expected_escalate"])
            return data

    def list_items(self, program_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM items WHERE program_id = ? ORDER BY item_id ASC",
                (program_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["raw_payload"] = json.loads(d["raw_payload_json"])
                d["expected_escalate"] = bool(d["expected_escalate"])
                out.append(d)
            return out

    # --- Preprocess Cache (Heavy Video/Audio Decoding Cache) ---

    def get_preprocess_cache(
        self, program_id: str, asset_id: str, tool_name: str
    ) -> dict[str, Any] | None:
        cache_key = f"{program_id}::{tool_name}::{asset_id}"
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM preprocess_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE preprocess_cache SET hit_count = hit_count + 1 WHERE cache_key = ?",
                (cache_key,),
            )
            return json.loads(row["payload_json"])

    def set_preprocess_cache(
        self,
        program_id: str,
        asset_id: str,
        tool_name: str,
        payload: dict[str, Any],
    ) -> None:
        cache_key = f"{program_id}::{tool_name}::{asset_id}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO preprocess_cache (
                    cache_key, program_id, asset_id, tool_name, payload_json, hit_count, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json=excluded.payload_json
                """,
                (
                    cache_key,
                    program_id,
                    asset_id,
                    tool_name,
                    json.dumps(payload),
                    utc_now_iso(),
                ),
            )

    # --- Applied Labels (Idempotent on item_id + guideline_version) ---

    def upsert_applied_label(
        self,
        item_id: str,
        program_id: str,
        guideline_version: str,
        label: str,
        guideline_chunk_id: str,
        confidence: float,
        reasoning: str,
        model_tier: str,
        model_id: str,
        status: str = "auto_applied",
    ) -> AppliedLabelRecord:
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute(
                """
                SELECT label_id FROM applied_labels
                WHERE item_id = ? AND guideline_version = ?
                """,
                (item_id, guideline_version),
            ).fetchone()
            label_id = (
                existing["label_id"] if existing else f"lbl-{uuid.uuid4().hex[:10]}"
            )
            conn.execute(
                """
                INSERT INTO applied_labels (
                    label_id, item_id, program_id, guideline_version, label,
                    guideline_chunk_id, confidence, reasoning, model_tier,
                    model_id, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id, guideline_version) DO UPDATE SET
                    label=excluded.label,
                    guideline_chunk_id=excluded.guideline_chunk_id,
                    confidence=excluded.confidence,
                    reasoning=excluded.reasoning,
                    model_tier=excluded.model_tier,
                    model_id=excluded.model_id,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    label_id,
                    item_id,
                    program_id,
                    guideline_version,
                    label,
                    guideline_chunk_id,
                    confidence,
                    reasoning,
                    model_tier,
                    model_id,
                    status,
                    now,
                ),
            )
        return AppliedLabelRecord(
            label_id=label_id,
            item_id=item_id,
            program_id=program_id,
            guideline_version=guideline_version,
            label=label,
            guideline_chunk_id=guideline_chunk_id,
            confidence=confidence,
            reasoning=reasoning,
            model_tier=model_tier,
            model_id=model_id,
            status=status,  # type: ignore[arg-type]
            updated_at=now,
        )

    def get_applied_label(
        self, item_id: str, guideline_version: str
    ) -> AppliedLabelRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM applied_labels
                WHERE item_id = ? AND guideline_version = ?
                """,
                (item_id, guideline_version),
            ).fetchone()
            return AppliedLabelRecord(**dict(row)) if row else None

    def list_applied_labels(
        self, program_id: str, guideline_version: str | None = None
    ) -> list[AppliedLabelRecord]:
        with self.connect() as conn:
            if guideline_version:
                rows = conn.execute(
                    """
                    SELECT * FROM applied_labels
                    WHERE program_id = ? AND guideline_version = ?
                    ORDER BY item_id ASC
                    """,
                    (program_id, guideline_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM applied_labels
                    WHERE program_id = ?
                    ORDER BY guideline_version ASC, item_id ASC
                    """,
                    (program_id,),
                ).fetchall()
            return [AppliedLabelRecord(**dict(r)) for r in rows]

    # --- Review Tickets (Idempotent on item_id + guideline_version + reason_code) ---

    def upsert_review_ticket(
        self,
        item_id: str,
        program_id: str,
        guideline_version: str,
        review_type: str,
        reason_code: str,
        proposed_label: str | None = None,
        proposed_chunk_id: str | None = None,
        confidence: float = 0.0,
        reasoning: str = "",
    ) -> ReviewTicket:
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute(
                """
                SELECT ticket_id, status, reviewer_final_label, reviewer_reasoning, created_at, resolved_at
                FROM review_tickets
                WHERE item_id = ? AND guideline_version = ? AND reason_code = ?
                """,
                (item_id, guideline_version, reason_code),
            ).fetchone()
            ticket_id = (
                existing["ticket_id"] if existing else f"tkt-{uuid.uuid4().hex[:10]}"
            )
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT INTO review_tickets (
                    ticket_id, item_id, program_id, guideline_version, review_type,
                    reason_code, proposed_label, proposed_chunk_id, confidence,
                    reasoning, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                ON CONFLICT(item_id, guideline_version, reason_code) DO UPDATE SET
                    review_type=excluded.review_type,
                    proposed_label=excluded.proposed_label,
                    proposed_chunk_id=excluded.proposed_chunk_id,
                    confidence=excluded.confidence,
                    reasoning=excluded.reasoning
                """,
                (
                    ticket_id,
                    item_id,
                    program_id,
                    guideline_version,
                    review_type,
                    reason_code,
                    proposed_label,
                    proposed_chunk_id,
                    confidence,
                    reasoning,
                    created_at,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM review_tickets
                WHERE item_id = ? AND guideline_version = ? AND reason_code = ?
                """,
                (item_id, guideline_version, reason_code),
            ).fetchone()
            return ReviewTicket(**dict(row))

    def get_review_ticket_by_id(self, ticket_id: str) -> ReviewTicket | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM review_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            return ReviewTicket(**dict(row)) if row else None

    def list_review_tickets(
        self,
        program_id: str,
        guideline_version: str | None = None,
        review_type: str | None = None,
        status: str | None = None,
    ) -> list[ReviewTicket]:
        query = "SELECT * FROM review_tickets WHERE program_id = ?"
        params: list[Any] = [program_id]
        if guideline_version:
            query += " AND guideline_version = ?"
            params.append(guideline_version)
        if review_type:
            query += " AND review_type = ?"
            params.append(review_type)
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC, item_id ASC"
        with self.connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [ReviewTicket(**dict(r)) for r in rows]

    def resolve_review_ticket(
        self,
        ticket_id: str,
        status: str,
        final_label: str,
        reviewer_reasoning: str,
    ) -> ReviewTicket:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE review_tickets
                SET status = ?, reviewer_final_label = ?, reviewer_reasoning = ?, resolved_at = ?
                WHERE ticket_id = ?
                """,
                (status, final_label, reviewer_reasoning, now, ticket_id),
            )
            row = conn.execute(
                "SELECT * FROM review_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Review ticket not found: {ticket_id}")
            return ReviewTicket(**dict(row))

    # --- Dead-Letter Queue (Separate from Human Review Queue) ---

    def insert_dead_letter(
        self,
        item_id: str,
        asset_id: str,
        program_id: str,
        guideline_version: str,
        modality: str,
        tool_name: str,
        retry_attempts: int,
        error_type: str,
        error_message: str,
    ) -> DeadLetterRecord:
        now = utc_now_iso()
        dlq_id = f"dlq-{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO dead_letter_queue (
                    dlq_id, item_id, asset_id, program_id, guideline_version,
                    modality, tool_name, retry_attempts, error_type,
                    error_message, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    dlq_id,
                    item_id,
                    asset_id,
                    program_id,
                    guideline_version,
                    modality,
                    tool_name,
                    retry_attempts,
                    error_type,
                    error_message,
                    now,
                ),
            )
        return DeadLetterRecord(
            dlq_id=dlq_id,
            item_id=item_id,
            asset_id=asset_id,
            program_id=program_id,
            guideline_version=guideline_version,
            modality=modality,
            tool_name=tool_name,
            retry_attempts=retry_attempts,
            error_type=error_type,
            error_message=error_message,
            status="open",
            created_at=now,
        )

    def list_dead_letters(
        self, program_id: str, status: str | None = None
    ) -> list[DeadLetterRecord]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    """
                    SELECT * FROM dead_letter_queue
                    WHERE program_id = ? AND status = ?
                    ORDER BY created_at DESC
                    """,
                    (program_id, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM dead_letter_queue
                    WHERE program_id = ?
                    ORDER BY created_at DESC
                    """,
                    (program_id,),
                ).fetchall()
            return [DeadLetterRecord(**dict(r)) for r in rows]

    def resolve_dead_letter(self, dlq_id: str) -> DeadLetterRecord:
        with self.connect() as conn:
            conn.execute(
                "UPDATE dead_letter_queue SET status = 'resolved' WHERE dlq_id = ?",
                (dlq_id,),
            )
            row = conn.execute(
                "SELECT * FROM dead_letter_queue WHERE dlq_id = ?",
                (dlq_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"DLQ record not found: {dlq_id}")
            return DeadLetterRecord(**dict(row))

    # --- Long-Term Confirmed Exemplar Store ---

    def insert_exemplar(
        self,
        program_id: str,
        guideline_version: str,
        guideline_chunk_id: str,
        item_id: str,
        modality: str,
        input_summary: str,
        confirmed_label: str,
        reasoning: str,
        source: str,
    ) -> ExemplarRecord:
        now = utc_now_iso()
        exemplar_id = f"exm-{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            # Remove prior exemplar for same (program_id, guideline_version, item_id) to keep latest confirmed
            conn.execute(
                """
                DELETE FROM exemplars
                WHERE program_id = ? AND guideline_version = ? AND item_id = ?
                """,
                (program_id, guideline_version, item_id),
            )
            conn.execute(
                """
                INSERT INTO exemplars (
                    exemplar_id, program_id, guideline_version, guideline_chunk_id,
                    item_id, modality, input_summary, confirmed_label, reasoning,
                    source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exemplar_id,
                    program_id,
                    guideline_version,
                    guideline_chunk_id,
                    item_id,
                    modality,
                    input_summary,
                    confirmed_label,
                    reasoning,
                    source,
                    now,
                ),
            )
        return ExemplarRecord(
            exemplar_id=exemplar_id,
            program_id=program_id,
            guideline_version=guideline_version,
            guideline_chunk_id=guideline_chunk_id,
            item_id=item_id,
            modality=modality,
            input_summary=input_summary,
            confirmed_label=confirmed_label,
            reasoning=reasoning,
            source=source,  # type: ignore[arg-type]
            created_at=now,
        )

    def list_exemplars(
        self, program_id: str, guideline_version: str | None = None
    ) -> list[ExemplarRecord]:
        with self.connect() as conn:
            if guideline_version:
                rows = conn.execute(
                    """
                    SELECT * FROM exemplars
                    WHERE program_id = ? AND guideline_version = ?
                    ORDER BY created_at DESC
                    """,
                    (program_id, guideline_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM exemplars
                    WHERE program_id = ?
                    ORDER BY guideline_version DESC, created_at DESC
                    """,
                    (program_id,),
                ).fetchall()
            return [ExemplarRecord(**dict(r)) for r in rows]

    # --- Disagreements & Routing Overrides ---

    def insert_disagreement(
        self,
        item_id: str,
        program_id: str,
        guideline_version: str,
        guideline_chunk_id: str,
        section_key: str,
        system_label: str,
        final_label: str,
        reviewer_reasoning: str,
    ) -> DisagreementRecord:
        now = utc_now_iso()
        disagreement_id = f"dis-{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO disagreements (
                    disagreement_id, item_id, program_id, guideline_version,
                    guideline_chunk_id, section_key, system_label, final_label,
                    reviewer_reasoning, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    disagreement_id,
                    item_id,
                    program_id,
                    guideline_version,
                    guideline_chunk_id,
                    section_key,
                    system_label,
                    final_label,
                    reviewer_reasoning,
                    now,
                ),
            )
        return DisagreementRecord(
            disagreement_id=disagreement_id,
            item_id=item_id,
            program_id=program_id,
            guideline_version=guideline_version,
            guideline_chunk_id=guideline_chunk_id,
            section_key=section_key,
            system_label=system_label,
            final_label=final_label,
            reviewer_reasoning=reviewer_reasoning,
            created_at=now,
        )

    def list_disagreements(
        self, program_id: str, guideline_version: str | None = None
    ) -> list[DisagreementRecord]:
        with self.connect() as conn:
            if guideline_version:
                rows = conn.execute(
                    """
                    SELECT * FROM disagreements
                    WHERE program_id = ? AND guideline_version = ?
                    ORDER BY created_at DESC
                    """,
                    (program_id, guideline_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM disagreements
                    WHERE program_id = ?
                    ORDER BY created_at DESC
                    """,
                    (program_id,),
                ).fetchall()
            return [DisagreementRecord(**dict(r)) for r in rows]

    def set_routing_override(
        self,
        program_id: str,
        label_category: str,
        force_tier: str,
        reason: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO routing_overrides (
                    program_id, label_category, force_tier, reason, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(program_id, label_category) DO UPDATE SET
                    force_tier=excluded.force_tier,
                    reason=excluded.reason
                """,
                (program_id, label_category, force_tier, reason, utc_now_iso()),
            )

    def list_routing_overrides(self, program_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM routing_overrides WHERE program_id = ? ORDER BY label_category ASC",
                (program_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Prefix Cache Ledger ---

    def record_prefix_cache_event(
        self,
        program_id: str,
        guideline_version: str,
        prefix_hash: str,
        cache_hit: bool,
        prefix_tokens: int,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO prefix_cache_events (
                    event_id, program_id, guideline_version, prefix_hash,
                    cache_hit, prefix_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"pce-{uuid.uuid4().hex[:10]}",
                    program_id,
                    guideline_version,
                    prefix_hash,
                    1 if cache_hit else 0,
                    prefix_tokens,
                    utc_now_iso(),
                ),
            )

    def list_prefix_cache_events(
        self, program_id: str, guideline_version: str | None = None
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if guideline_version:
                rows = conn.execute(
                    """
                    SELECT * FROM prefix_cache_events
                    WHERE program_id = ? AND guideline_version = ?
                    ORDER BY created_at ASC
                    """,
                    (program_id, guideline_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM prefix_cache_events
                    WHERE program_id = ?
                    ORDER BY created_at ASC
                    """,
                    (program_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Trace Spans ---

    def insert_trace_span(self, span: TraceSpan) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO trace_spans (
                    span_id, trace_id, parent_span_id, item_id, program_id,
                    guideline_version, component, operation, duration_ms,
                    status, attributes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span.span_id,
                    span.trace_id,
                    span.parent_span_id,
                    span.item_id,
                    span.program_id,
                    span.guideline_version,
                    span.component,
                    span.operation,
                    span.duration_ms,
                    span.status,
                    json.dumps(span.attributes),
                    span.created_at,
                ),
            )

    def list_trace_spans(
        self,
        program_id: str,
        item_id: str | None = None,
        guideline_version: str | None = None,
    ) -> list[TraceSpan]:
        query = "SELECT * FROM trace_spans WHERE program_id = ?"
        params: list[Any] = [program_id]
        if item_id:
            query += " AND item_id = ?"
            params.append(item_id)
        if guideline_version:
            query += " AND guideline_version = ?"
            params.append(guideline_version)
        query += " ORDER BY created_at ASC, rowid ASC"
        with self.connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [
                TraceSpan(
                    span_id=r["span_id"],
                    trace_id=r["trace_id"],
                    parent_span_id=r["parent_span_id"],
                    item_id=r["item_id"],
                    program_id=r["program_id"],
                    guideline_version=r["guideline_version"],
                    component=r["component"],
                    operation=r["operation"],
                    duration_ms=r["duration_ms"],
                    status=r["status"],
                    attributes=json.loads(r["attributes_json"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    # --- Eval Runs ---

    def save_eval_run(
        self,
        program_id: str,
        guideline_version: str,
        passed: bool,
        report: dict[str, Any],
    ) -> str:
        eval_id = f"evl-{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    eval_id, program_id, guideline_version, passed, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    program_id,
                    guideline_version,
                    1 if passed else 0,
                    json.dumps(report),
                    utc_now_iso(),
                ),
            )
        return eval_id

    def get_latest_eval_run(
        self, program_id: str, guideline_version: str | None = None
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            if guideline_version:
                row = conn.execute(
                    """
                    SELECT * FROM eval_runs
                    WHERE program_id = ? AND guideline_version = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (program_id, guideline_version),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM eval_runs
                    WHERE program_id = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (program_id,),
                ).fetchone()
            if not row:
                return None
            return json.loads(row["report_json"])
