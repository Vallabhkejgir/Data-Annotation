"""Agent-to-Agent (A2A) protocol envelopes and span-traced handoff dispatcher."""

from __future__ import annotations

import uuid

from app.models.schemas import A2AResultEnvelope, A2ATaskEnvelope


def create_a2a_task_envelope(
    *,
    trace_id: str,
    parent_span_id: str | None,
    program_id: str,
    guideline_version: str,
    item_id: str,
    asset_id: str,
    modality: str,
    allowed_tools: list[str],
    max_react_steps: int = 4,
) -> A2ATaskEnvelope:
    return A2ATaskEnvelope(
        task_id=f"a2a-{uuid.uuid4().hex[:10]}",
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        program_id=program_id,
        guideline_version=guideline_version,
        item_id=item_id,
        asset_id=asset_id,
        modality=modality,
        allowed_tools=allowed_tools,
        max_react_steps=max_react_steps,
    )


__all__ = ["A2ATaskEnvelope", "A2AResultEnvelope", "create_a2a_task_envelope"]
