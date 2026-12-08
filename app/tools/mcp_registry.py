"""Typed MCP tool contracts with citation enforcement, preprocess caching, bounded retries, and DLQ."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from app.config import get_settings
from app.knowledge.parser import scan_text_for_injection
from app.models.schemas import AppliedLabelRecord, DeadLetterRecord, ReviewTicket
from app.observability.tracer import TraceRecorder
from app.storage.db import Database


class MCPContractError(Exception):
    """Base error for MCP tool contract violations."""


class MissingCitationError(MCPContractError):
    """Raised when apply_label is called without a valid guideline_chunk_id."""


class ToolAllowlistError(MCPContractError):
    """Raised when a modality sub-agent invokes a tool outside its allowlist."""


class TransientToolExecutionError(Exception):
    """Raised when a tool encounters a transient gateway timeout or corrupted asset decode failure."""


class ToolRetriesExhaustedError(Exception):
    """Raised after MAX_TOOL_RETRIES failed attempts; item has been routed to the Dead-Letter Queue."""

    def __init__(self, dlq_record: DeadLetterRecord) -> None:
        super().__init__(
            f"Tool '{dlq_record.tool_name}' failed after {dlq_record.retry_attempts} retries: {dlq_record.error_message}"
        )
        self.dlq_record = dlq_record


MCP_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "parse_video": {
        "name": "parse_video",
        "mode": "READ",
        "cacheable": True,
        "parameters": {"asset_id": "string"},
        "returns": {"transcript": "string", "frames": "list[string]", "scenes": "list[string]"},
    },
    "parse_audio": {
        "name": "parse_audio",
        "mode": "READ",
        "cacheable": True,
        "parameters": {"asset_id": "string"},
        "returns": {"transcript": "string", "diarization": "list[string]"},
    },
    "fetch_asset": {
        "name": "fetch_asset",
        "mode": "READ",
        "cacheable": False,
        "parameters": {"asset_id": "string", "modality": "string"},
        "returns": {"raw_content": "string", "metadata": "dict"},
    },
    "apply_label": {
        "name": "apply_label",
        "mode": "WRITE",
        "idempotent_key": "(item_id, guideline_version)",
        "parameters": {
            "item_id": "string",
            "label": "string",
            "guideline_chunk_id": "string (REQUIRED, must exist in versioned index)",
        },
        "returns": {"label_id": "string"},
    },
    "flag_for_review": {
        "name": "flag_for_review",
        "mode": "WRITE",
        "idempotent_key": "(item_id, guideline_version, reason_code)",
        "parameters": {"item_id": "string", "reason": "string"},
        "returns": {"ticket_id": "string"},
    },
}


class MCPToolRegistry:
    """Least-privilege, modality-allowlisted MCP tool registry."""

    def __init__(
        self,
        db: Database,
        tracer: TraceRecorder,
        max_retries: int | None = None,
        retry_base_delay_sec: float | None = None,
    ) -> None:
        self.db = db
        self.tracer = tracer
        settings = get_settings()
        self.max_retries = (
            max_retries if max_retries is not None else settings.max_tool_retries
        )
        self.retry_base_delay_sec = (
            retry_base_delay_sec
            if retry_base_delay_sec is not None
            else settings.tool_retry_base_delay_sec
        )
        self._custom_tools: dict[str, Callable[..., dict[str, Any]]] = {}

    def register_custom_read_tool(
        self,
        tool_name: str,
        handler: Callable[..., dict[str, Any]],
        schema: dict[str, Any] | None = None,
    ) -> None:
        """Register a custom modality read tool (Follow-up 6)."""
        self._custom_tools[tool_name] = handler
        MCP_TOOL_SCHEMAS[tool_name] = schema or {
            "name": tool_name,
            "mode": "READ",
            "cacheable": True,
            "parameters": {"asset_id": "string"},
        }

    @staticmethod
    def assert_tool_allowed(tool_name: str, allowed_tools: list[str]) -> None:
        if tool_name not in allowed_tools:
            raise ToolAllowlistError(
                f"Tool '{tool_name}' is not in modality allowlist {allowed_tools}"
            )

    def _lookup_asset_payload(self, program_id: str, asset_id: str) -> dict[str, Any]:
        item = self.db.get_item_by_asset(program_id, asset_id)
        if not item:
            raise TransientToolExecutionError(
                f"Asset '{asset_id}' not found in program '{program_id}' isolated store"
            )
        payload: dict[str, Any] = item["raw_payload"]
        # Check for simulated transient or corrupted asset failure
        fail_count = int(payload.get("simulate_transient_failures", 0))
        if payload.get("corrupted_stream") is True:
            raise TransientToolExecutionError(
                f"Corrupted media stream header while decoding asset '{asset_id}'"
            )
        if fail_count > 0:
            attempt_tracker = int(payload.get("_attempt_tracker", 0)) + 1
            payload["_attempt_tracker"] = attempt_tracker
            if attempt_tracker <= fail_count:
                raise TransientToolExecutionError(
                    f"Transient media gateway timeout on asset '{asset_id}' (attempt {attempt_tracker})"
                )
        return payload

    def parse_video(
        self,
        *,
        program_id: str,
        asset_id: str,
    ) -> dict[str, Any]:
        """READ heavy tool: extract video transcript, sampled frames, and scene descriptions (cached)."""
        cached = self.db.get_preprocess_cache(program_id, asset_id, "parse_video")
        if cached is not None:
            result = dict(cached)
            result["from_cache"] = True
            return result

        payload = self._lookup_asset_payload(program_id, asset_id)
        transcript = str(payload.get("transcript", ""))
        frames = list(payload.get("frames", []))
        scenes = list(payload.get("scenes", []))
        combined_text = " ".join([transcript] + frames + scenes)
        inj_detected, inj_reason, inj_match = scan_text_for_injection(combined_text)

        decoded = {
            "asset_id": asset_id,
            "transcript": transcript,
            "frames": frames,
            "scenes": scenes,
            "injection_detected": inj_detected,
            "injection_reason": inj_reason,
            "injection_match": inj_match,
            "from_cache": False,
        }
        self.db.set_preprocess_cache(program_id, asset_id, "parse_video", decoded)
        return decoded

    def parse_audio(
        self,
        *,
        program_id: str,
        asset_id: str,
    ) -> dict[str, Any]:
        """READ heavy tool: extract audio transcript and speaker diarization (cached)."""
        cached = self.db.get_preprocess_cache(program_id, asset_id, "parse_audio")
        if cached is not None:
            result = dict(cached)
            result["from_cache"] = True
            return result

        payload = self._lookup_asset_payload(program_id, asset_id)
        transcript = str(payload.get("transcript", ""))
        diarization = list(payload.get("diarization", []))
        combined_text = " ".join([transcript] + diarization)
        inj_detected, inj_reason, inj_match = scan_text_for_injection(combined_text)

        decoded = {
            "asset_id": asset_id,
            "transcript": transcript,
            "diarization": diarization,
            "injection_detected": inj_detected,
            "injection_reason": inj_reason,
            "injection_match": inj_match,
            "from_cache": False,
        }
        self.db.set_preprocess_cache(program_id, asset_id, "parse_audio", decoded)
        return decoded

    def fetch_asset(
        self,
        *,
        program_id: str,
        asset_id: str,
        modality: str,
    ) -> dict[str, Any]:
        """READ low-blast-radius tool: fetch raw text/image/custom asset content with injection check."""
        payload = self._lookup_asset_payload(program_id, asset_id)
        raw_content = str(
            payload.get("text")
            or payload.get("caption")
            or payload.get("ocr_text")
            or payload.get("raw_content")
            or ""
        )
        metadata = dict(payload.get("metadata", {}))
        visual_tags = list(payload.get("visual_tags", []))
        combined = f"{raw_content} {' '.join(visual_tags)}"
        inj_detected, inj_reason, inj_match = scan_text_for_injection(combined)

        return {
            "asset_id": asset_id,
            "modality": modality,
            "raw_content": raw_content,
            "visual_tags": visual_tags,
            "metadata": metadata,
            "injection_detected": inj_detected,
            "injection_reason": inj_reason,
            "injection_match": inj_match,
            "from_cache": False,
        }

    async def execute_read_tool_with_retry(
        self,
        *,
        trace_id: str,
        parent_span_id: str | None,
        program_id: str,
        guideline_version: str,
        item_id: str,
        asset_id: str,
        modality: str,
        tool_name: str,
        allowed_tools: list[str],
    ) -> tuple[dict[str, Any], int]:
        """Run an allowlisted read tool with bounded retries and exponential backoff.

        If retries are exhausted, routes the item to `dead_letter_queue` (separate from human
        ambiguity review queue) and raises `ToolRetriesExhaustedError`.
        """
        self.assert_tool_allowed(tool_name, allowed_tools)

        attempts = 0
        last_exc: Exception | None = None

        while attempts < self.max_retries:
            attempts += 1
            try:
                with self.tracer.span(
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                    item_id=item_id,
                    program_id=program_id,
                    guideline_version=guideline_version,
                    component="mcp_tool",
                    operation=tool_name,
                    initial_attributes={
                        "asset_id": asset_id,
                        "modality": modality,
                        "attempt": attempts,
                    },
                ) as span_attrs:
                    if tool_name == "parse_video":
                        out = self.parse_video(program_id=program_id, asset_id=asset_id)
                    elif tool_name == "parse_audio":
                        out = self.parse_audio(program_id=program_id, asset_id=asset_id)
                    elif tool_name == "fetch_asset":
                        out = self.fetch_asset(
                            program_id=program_id, asset_id=asset_id, modality=modality
                        )
                    elif tool_name in self._custom_tools:
                        out = self._custom_tools[tool_name](
                            program_id=program_id, asset_id=asset_id, modality=modality
                        )
                    else:
                        raise MCPContractError(f"Unknown MCP read tool: {tool_name}")

                    span_attrs["from_cache"] = bool(out.get("from_cache", False))
                    span_attrs["injection_detected"] = bool(
                        out.get("injection_detected", False)
                    )
                    return out, attempts - 1
            except TransientToolExecutionError as exc:
                last_exc = exc
                if attempts < self.max_retries:
                    delay = self.retry_base_delay_sec * (2 ** (attempts - 1))
                    await asyncio.sleep(delay)

        # Retries exhausted -> route to Dead-Letter Queue (NOT human review queue!)
        err_type = type(last_exc).__name__ if last_exc else "ToolExecutionError"
        err_msg = str(last_exc) if last_exc else "Unknown tool failure"
        dlq_record = self.db.insert_dead_letter(
            item_id=item_id,
            asset_id=asset_id,
            program_id=program_id,
            guideline_version=guideline_version,
            modality=modality,
            tool_name=tool_name,
            retry_attempts=attempts,
            error_type=err_type,
            error_message=err_msg,
        )
        raise ToolRetriesExhaustedError(dlq_record)

    def apply_label(
        self,
        *,
        trace_id: str,
        parent_span_id: str | None = None,
        program_id: str,
        guideline_version: str,
        item_id: str,
        label: str,
        guideline_chunk_id: str | None,
        confidence: float = 1.0,
        reasoning: str = "",
        model_tier: str = "FAST_MODEL",
        model_id: str = "deterministic-mock",
        status: str = "auto_applied",
    ) -> AppliedLabelRecord:
        """WRITE idempotent tool: apply label ONLY if a valid versioned `guideline_chunk_id` is cited.

        Hard contract invariant:
        - Refuses to run (`MissingCitationError`) if `guideline_chunk_id` is empty/None or does not
          exist in `(program_id, guideline_version)`.
        - Idempotent on `(item_id, guideline_version)`: retries update in place and return the same
          `label_id` without creating duplicate or conflicting label records.
        """
        with self.tracer.span(
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            item_id=item_id,
            program_id=program_id,
            guideline_version=guideline_version,
            component="mcp_tool",
            operation="apply_label",
            initial_attributes={
                "label": label,
                "guideline_chunk_id": guideline_chunk_id or "",
            },
        ) as span_attrs:
            if not guideline_chunk_id or not guideline_chunk_id.strip():
                span_attrs["_set_status"]("blocked")
                raise MissingCitationError(
                    "apply_label refused: guideline_chunk_id is required for every applied label."
                )

            chunk = self.db.get_chunk_by_id(
                program_id, guideline_version, guideline_chunk_id.strip()
            )
            if chunk is None:
                span_attrs["_set_status"]("blocked")
                raise MissingCitationError(
                    f"apply_label refused: guideline_chunk_id '{guideline_chunk_id}' does not exist in "
                    f"({program_id}, {guideline_version})."
                )

            record = self.db.upsert_applied_label(
                item_id=item_id,
                program_id=program_id,
                guideline_version=guideline_version,
                label=label.strip().upper(),
                guideline_chunk_id=chunk.chunk_id,
                confidence=confidence,
                reasoning=reasoning,
                model_tier=model_tier,
                model_id=model_id,
                status=status,
            )
            span_attrs["label_id"] = record.label_id
            return record

    def flag_for_review(
        self,
        *,
        trace_id: str,
        parent_span_id: str | None = None,
        program_id: str,
        guideline_version: str,
        item_id: str,
        reason: str,
        review_type: str = "flagged",
        proposed_label: str | None = None,
        proposed_chunk_id: str | None = None,
        confidence: float = 0.0,
        reasoning: str = "",
    ) -> ReviewTicket:
        """WRITE idempotent tool: create or update a human review ticket keyed on (item_id, version, reason)."""
        with self.tracer.span(
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            item_id=item_id,
            program_id=program_id,
            guideline_version=guideline_version,
            component="mcp_tool",
            operation="flag_for_review",
            initial_attributes={
                "reason": reason,
                "review_type": review_type,
                "proposed_label": proposed_label or "",
            },
        ) as span_attrs:
            ticket = self.db.upsert_review_ticket(
                item_id=item_id,
                program_id=program_id,
                guideline_version=guideline_version,
                review_type=review_type,
                reason_code=reason,
                proposed_label=proposed_label,
                proposed_chunk_id=proposed_chunk_id,
                confidence=confidence,
                reasoning=reasoning,
            )
            span_attrs["ticket_id"] = ticket.ticket_id
            return ticket
