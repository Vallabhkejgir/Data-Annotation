"""Context-propagated span observability for every retrieval, tool call, A2A hop, and guardrail."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Literal

from app.models.schemas import TraceSpan
from app.storage.db import Database, utc_now_iso


class TraceRecorder:
    """Records structured TraceSpan waterfalls tagged with item_id and guideline_version."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def new_trace_id(self) -> str:
        return f"trc-{uuid.uuid4().hex[:12]}"

    @contextmanager
    def span(
        self,
        *,
        trace_id: str,
        item_id: str,
        program_id: str,
        guideline_version: str,
        component: str,
        operation: str,
        parent_span_id: str | None = None,
        initial_attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        span_id = f"spn-{uuid.uuid4().hex[:10]}"
        attrs: dict[str, Any] = dict(initial_attributes or {})
        attrs["_span_id"] = span_id
        status_holder: dict[str, Literal["ok", "error", "blocked", "escalated"]] = {
            "status": "ok"
        }
        attrs["_set_status"] = lambda s: status_holder.__setitem__("status", s)

        start = time.perf_counter()
        try:
            yield attrs
        except Exception as exc:
            status_holder["status"] = "error"
            attrs["error_type"] = type(exc).__name__
            attrs["error_message"] = str(exc)
            raise
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
            clean_attrs = {
                k: v
                for k, v in attrs.items()
                if not k.startswith("_") and not callable(v)
            }
            trace_span = TraceSpan(
                span_id=span_id,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
                item_id=item_id,
                program_id=program_id,
                guideline_version=guideline_version,
                component=component,
                operation=operation,
                duration_ms=duration_ms,
                status=status_holder["status"],
                attributes=clean_attrs,
                created_at=utc_now_iso(),
            )
            self.db.insert_trace_span(trace_span)
