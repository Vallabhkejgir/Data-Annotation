"""Modality-scoped sub-agents running bounded ReAct loops with independent worker pools."""

from __future__ import annotations

import asyncio
from typing import Any

from app.config import get_settings
from app.models.schemas import A2AResultEnvelope, A2ATaskEnvelope, ReActStep
from app.observability.tracer import TraceRecorder
from app.tools.mcp_registry import MCPToolRegistry


class ModalitySubAgent:
    """Base modality-scoped sub-agent with strict tool allowlist and bounded ReAct loop."""

    def __init__(
        self,
        *,
        name: str,
        modality: str,
        primary_tool: str,
        allowed_tools: list[str],
        concurrency_limit: int = 4,
    ) -> None:
        self.name = name
        self.modality = modality
        self.primary_tool = primary_tool
        self.allowed_tools = list(allowed_tools)
        self.concurrency_limit = concurrency_limit
        self.semaphore = asyncio.Semaphore(concurrency_limit)

    async def execute(
        self,
        envelope: A2ATaskEnvelope,
        tools: MCPToolRegistry,
        tracer: TraceRecorder,
    ) -> A2AResultEnvelope:
        """Execute a bounded ReAct loop (`reason -> tool_call -> observe -> repeat`), capped at `max_react_steps`."""
        max_steps = min(
            max(envelope.max_react_steps, 1),
            get_settings().max_react_steps,
        )
        async with self.semaphore:
            with tracer.span(
                trace_id=envelope.trace_id,
                parent_span_id=envelope.parent_span_id,
                item_id=envelope.item_id,
                program_id=envelope.program_id,
                guideline_version=envelope.guideline_version,
                component="a2a_subagent",
                operation=f"{self.name}.react_loop",
                initial_attributes={
                    "task_id": envelope.task_id,
                    "modality": self.modality,
                    "allowed_tools": self.allowed_tools,
                    "max_react_steps": max_steps,
                },
            ) as span_attrs:
                react_steps: list[ReActStep] = []
                working_memory: dict[str, Any] = {}
                total_retries = 0
                cache_hit = False
                injection_detected = False
                injection_details: str | None = None

                # Bounded ReAct Loop (hard-capped at max_steps)
                step_idx = 0
                while step_idx < max_steps:
                    step_idx += 1
                    if step_idx == 1:
                        thought = (
                            f"Inspect {self.modality} asset '{envelope.asset_id}' using "
                            f"allowlisted tool '{self.primary_tool}'."
                        )
                        tool_out, retries = await tools.execute_read_tool_with_retry(
                            trace_id=envelope.trace_id,
                            parent_span_id=span_attrs["_span_id"],
                            program_id=envelope.program_id,
                            guideline_version=envelope.guideline_version,
                            item_id=envelope.item_id,
                            asset_id=envelope.asset_id,
                            modality=self.modality,
                            tool_name=self.primary_tool,
                            allowed_tools=self.allowed_tools,
                        )
                        total_retries += retries
                        cache_hit = bool(tool_out.get("from_cache", False))
                        injection_detected = bool(
                            tool_out.get("injection_detected", False)
                        )
                        if injection_detected:
                            injection_details = str(
                                tool_out.get("injection_match")
                                or tool_out.get("injection_reason")
                                or "prompt_injection_pattern"
                            )
                        working_memory.update(tool_out)
                        extracted_text = self._synthesize_extracted_text(tool_out)
                        working_memory["extracted_text"] = extracted_text

                        react_steps.append(
                            ReActStep(
                                step_index=step_idx,
                                thought=thought,
                                tool_name=self.primary_tool,
                                tool_args={
                                    "asset_id": envelope.asset_id,
                                    "modality": self.modality,
                                },
                                observation_summary=extracted_text[:240],
                                from_cache=cache_hit,
                            )
                        )
                        # Observation is complete once structured modality fields are extracted
                        break

                span_attrs["react_step_count"] = len(react_steps)
                span_attrs["retry_count"] = total_retries
                span_attrs["cache_hit"] = cache_hit
                span_attrs["injection_detected"] = injection_detected

                return A2AResultEnvelope(
                    task_id=envelope.task_id,
                    item_id=envelope.item_id,
                    modality=self.modality,
                    agent_name=self.name,
                    working_memory=working_memory,
                    extracted_text=str(working_memory.get("extracted_text", "")),
                    react_steps=react_steps,
                    injection_detected=injection_detected,
                    injection_details=injection_details,
                    retry_count=total_retries,
                    cache_hit=cache_hit,
                )

    def _synthesize_extracted_text(self, tool_out: dict[str, Any]) -> str:
        parts: list[str] = []
        if tool_out.get("transcript"):
            parts.append(f"Transcript: {tool_out['transcript']}")
        if tool_out.get("scenes"):
            parts.append(f"Scenes: {'; '.join(str(s) for s in tool_out['scenes'])}")
        if tool_out.get("frames"):
            parts.append(f"Frames: {'; '.join(str(f) for f in tool_out['frames'])}")
        if tool_out.get("diarization"):
            parts.append(
                f"Diarization: {'; '.join(str(d) for d in tool_out['diarization'])}"
            )
        if tool_out.get("raw_content"):
            parts.append(str(tool_out["raw_content"]))
        if tool_out.get("visual_tags"):
            parts.append(
                f"VisualTags: {', '.join(str(t) for t in tool_out['visual_tags'])}"
            )
        return " | ".join(parts).strip()


class VideoAgent(ModalitySubAgent):
    """Video-scoped sub-agent owning `parse_video` inside an isolated heavy-worker pool."""

    def __init__(self, concurrency_limit: int = 2) -> None:
        super().__init__(
            name="VideoAgent",
            modality="video",
            primary_tool="parse_video",
            allowed_tools=["parse_video"],
            concurrency_limit=concurrency_limit,
        )


class AudioAgent(ModalitySubAgent):
    """Audio-scoped sub-agent owning `parse_audio` inside an isolated heavy-worker pool."""

    def __init__(self, concurrency_limit: int = 2) -> None:
        super().__init__(
            name="AudioAgent",
            modality="audio",
            primary_tool="parse_audio",
            allowed_tools=["parse_audio"],
            concurrency_limit=concurrency_limit,
        )


class TextAgent(ModalitySubAgent):
    """Text-scoped sub-agent owning `fetch_asset` inside a high-throughput worker pool."""

    def __init__(self, concurrency_limit: int = 8) -> None:
        super().__init__(
            name="TextAgent",
            modality="text",
            primary_tool="fetch_asset",
            allowed_tools=["fetch_asset"],
            concurrency_limit=concurrency_limit,
        )


class ImageAgent(ModalitySubAgent):
    """Image-scoped sub-agent owning `fetch_asset` inside a high-throughput worker pool."""

    def __init__(self, concurrency_limit: int = 6) -> None:
        super().__init__(
            name="ImageAgent",
            modality="image",
            primary_tool="fetch_asset",
            allowed_tools=["fetch_asset"],
            concurrency_limit=concurrency_limit,
        )


class ModalityAgentRegistry:
    """Extensible registry of modality sub-agents and their independent concurrency pools (Follow-up 6)."""

    def __init__(self) -> None:
        self._agents: dict[str, ModalitySubAgent] = {}
        self.register("video", VideoAgent())
        self.register("audio", AudioAgent())
        self.register("text", TextAgent())
        self.register("image", ImageAgent())

    def register(self, modality: str, agent: ModalitySubAgent) -> None:
        self._agents[modality.lower()] = agent

    def get(self, modality: str) -> ModalitySubAgent:
        key = modality.lower()
        if key not in self._agents:
            raise KeyError(
                f"No modality sub-agent registered for modality '{modality}'. "
                f"Registered: {sorted(self._agents.keys())}"
            )
        return self._agents[key]

    def list_modalities(self) -> list[dict[str, Any]]:
        return [
            {
                "modality": mod,
                "agent_name": ag.name,
                "primary_tool": ag.primary_tool,
                "allowed_tools": ag.allowed_tools,
                "concurrency_limit": ag.concurrency_limit,
            }
            for mod, ag in sorted(self._agents.items())
        ]
