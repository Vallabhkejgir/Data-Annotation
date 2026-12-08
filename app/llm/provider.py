"""Provider-agnostic LLM interface with Gemini/model-gate HTTP adapter and DeterministicMockProvider."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config import get_settings
from app.models.schemas import (
    ExemplarRecord,
    GuidelineChunk,
    LabelDecision,
    RoutingDecision,
)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]{3,}", text.lower()))


class LLMProvider(ABC):
    """Provider-agnostic LLM interface (Follow-up 7)."""

    @abstractmethod
    async def complete_structured(
        self,
        *,
        routing: RoutingDecision,
        stable_prefix: str,
        dynamic_suffix: str,
        prefix_hash: str,
        prefix_cache_hit: bool,
        chunks: list[GuidelineChunk],
        exemplars: list[ExemplarRecord],
        working_memory: dict[str, Any],
        item_metadata: dict[str, Any] | None = None,
    ) -> LabelDecision:
        """Produce a structured LabelDecision grounded in a retrieved guideline_chunk_id."""

    @abstractmethod
    async def judge_label(
        self,
        *,
        item_text: str,
        predicted_label: str,
        gold_label: str,
        cited_chunk: GuidelineChunk | None,
    ) -> dict[str, Any]:
        """Calibrated LLM judge scoring label correctness and citation fidelity."""


class DeterministicMockProvider(LLMProvider):
    """Deterministic offline provider inspecting structural chunks, worked-example tables, and exemplars."""

    async def complete_structured(
        self,
        *,
        routing: RoutingDecision,
        stable_prefix: str,
        dynamic_suffix: str,
        prefix_hash: str,
        prefix_cache_hit: bool,
        chunks: list[GuidelineChunk],
        exemplars: list[ExemplarRecord],
        working_memory: dict[str, Any],
        item_metadata: dict[str, Any] | None = None,
    ) -> LabelDecision:
        meta = item_metadata or {}
        extracted_text = str(working_memory.get("extracted_text", ""))
        text_lower = extracted_text.lower()
        query_tokens = _tokenize(extracted_text)

        # Allow explicit test hooks for guardrail verification (missing citation, dont violation, low confidence)
        if meta.get("force_missing_citation"):
            return LabelDecision(
                label=str(meta.get("force_label", "SAFE_EDUCATIONAL")),
                confidence=0.92,
                guideline_chunk_id="",
                reasoning="Simulated missing citation output for guardrail test.",
                model_tier=routing.tier,
                model_id=routing.model_id or "mock-fast",
                prefix_hash=prefix_hash,
                prefix_cache_hit=prefix_cache_hit,
            )

        if meta.get("force_dont_violation_label"):
            primary_cid = chunks[0].chunk_id if chunks else ""
            dont_chunks = [c for c in chunks if c.chunk_type == "dont"]
            dont_cid = dont_chunks[0].chunk_id if dont_chunks else primary_cid
            return LabelDecision(
                label=str(meta["force_dont_violation_label"]).upper(),
                confidence=0.95,
                guideline_chunk_id=dont_cid,
                reasoning="Candidate label triggers explicit DONT rule check.",
                model_tier=routing.tier,
                model_id=routing.model_id or "mock-frontier",
                prefix_hash=prefix_hash,
                prefix_cache_hit=prefix_cache_hit,
                violated_dont_chunk_id=dont_cid,
            )

        # 1. Check confirmed long-term exemplars from the SAME guideline version first
        if exemplars:
            best_ex: ExemplarRecord | None = None
            best_ex_overlap = 0.0
            for ex in exemplars:
                ex_tokens = _tokenize(ex.input_summary)
                if ex_tokens and query_tokens:
                    overlap = len(query_tokens & ex_tokens) / len(ex_tokens)
                    if overlap > best_ex_overlap:
                        best_ex_overlap = overlap
                        best_ex = ex
            if best_ex and best_ex_overlap >= 0.45:
                return LabelDecision(
                    label=best_ex.confirmed_label,
                    confidence=0.93,
                    guideline_chunk_id=best_ex.guideline_chunk_id,
                    reasoning=(
                        f"Matched confirmed versioned exemplar '{best_ex.item_id}' "
                        f"({best_ex.source}): {best_ex.reasoning}"
                    ),
                    model_tier=routing.tier,
                    model_id=routing.model_id or "mock-fast",
                    prefix_hash=prefix_hash,
                    prefix_cache_hit=prefix_cache_hit,
                )

        # 2. Check worked_example table rows across retrieved chunks
        best_table_match: tuple[float, GuidelineChunk, str, str] | None = None
        for chunk in chunks:
            for row in chunk.worked_examples:
                row_tokens = _tokenize(row.input_pattern)
                if not row_tokens:
                    continue
                overlap = len(query_tokens & row_tokens) / len(row_tokens)
                if row.input_pattern.lower() in text_lower:
                    overlap = max(overlap, 0.90)
                if best_table_match is None or overlap > best_table_match[0]:
                    best_table_match = (overlap, chunk, row.expected_label, row.why)

        # 3. Check if an ambiguity_rule chunk governs the item
        ambiguity_chunks = [c for c in chunks if c.chunk_type == "ambiguity_rule"]
        if ambiguity_chunks and any(
            w in text_lower
            for w in ("satire", "parody", "news", "documentary", "borderline", "ambiguous", "glare", "occluded")
        ):
            amb_chunk = ambiguity_chunks[0]
            label_match = re.search(
                r"DEFAULT_LABEL\s*:\s*([A-Z0-9_]+)", amb_chunk.content
            )
            chosen_label = (
                label_match.group(1).upper()
                if label_match
                else (best_table_match[2].upper() if best_table_match else "AMBIGUOUS_CONTEXTUAL_REVIEW")
            )
            conf = float(meta.get("simulated_confidence", 0.84))
            return LabelDecision(
                label=chosen_label,
                confidence=conf,
                guideline_chunk_id=amb_chunk.chunk_id,
                reasoning=f"Resolved via Pass-2 ambiguity section '{amb_chunk.title}' ({amb_chunk.section_key}).",
                model_tier=routing.tier,
                model_id=routing.model_id or "mock-frontier",
                prefix_hash=prefix_hash,
                prefix_cache_hit=prefix_cache_hit,
            )

        if best_table_match and best_table_match[0] >= 0.30:
            _, matched_chunk, expected_label, why = best_table_match
            # Prefer citing the governing procedure_step/do/ambiguity chunk if one co-occurs, or the worked_example chunk
            governing_chunk = matched_chunk
            if matched_chunk.chunk_type == "worked_example":
                for c in chunks:
                    if c.chunk_type in ("procedure_step", "do", "ambiguity_rule"):
                        if expected_label.upper() in c.content.upper():
                            governing_chunk = c
                            break
            conf = float(meta.get("simulated_confidence", 0.91))
            return LabelDecision(
                label=expected_label.upper(),
                confidence=conf,
                guideline_chunk_id=governing_chunk.chunk_id,
                reasoning=f"Grounded in '{governing_chunk.title}' and worked example ({why}).",
                model_tier=routing.tier,
                model_id=routing.model_id or "mock-fast",
                prefix_hash=prefix_hash,
                prefix_cache_hit=prefix_cache_hit,
            )

        # 4. Inspect primary chunk for explicit TARGET_LABEL / DEFAULT_LABEL directives
        primary = chunks[0]
        label_directive = re.search(
            r"(?:TARGET_LABEL|DEFAULT_LABEL|APPLY_LABEL)\s*:\s*([A-Z0-9_]+)",
            primary.content,
        )
        chosen_label = (
            label_directive.group(1).upper()
            if label_directive
            else "GENERAL_COMPLIANT"
        )
        conf = float(meta.get("simulated_confidence", 0.86))
        return LabelDecision(
            label=chosen_label,
            confidence=conf,
            guideline_chunk_id=primary.chunk_id,
            reasoning=f"Applied governing rule from section {primary.section_key} ({primary.title}).",
            model_tier=routing.tier,
            model_id=routing.model_id or "mock-fast",
            prefix_hash=prefix_hash,
            prefix_cache_hit=prefix_cache_hit,
        )

    async def judge_label(
        self,
        *,
        item_text: str,
        predicted_label: str,
        gold_label: str,
        cited_chunk: GuidelineChunk | None,
    ) -> dict[str, Any]:
        exact_match = predicted_label.strip().upper() == gold_label.strip().upper()
        has_valid_citation = cited_chunk is not None
        chunk_mentions_label = bool(
            cited_chunk
            and (
                predicted_label.upper() in cited_chunk.content.upper()
                or any(
                    w.expected_label.upper() == predicted_label.upper()
                    for w in cited_chunk.worked_examples
                )
            )
        )
        score = 1.0 if (exact_match and has_valid_citation) else (0.5 if exact_match else 0.0)
        return {
            "judge_model": "calibrated-deterministic-judge-v1",
            "exact_match": exact_match,
            "citation_grounded": has_valid_citation and chunk_mentions_label,
            "score": score,
            "critique": (
                "Label matches gold annotation and is grounded in cited structural chunk."
                if exact_match and has_valid_citation
                else f"Mismatch: predicted={predicted_label}, gold={gold_label}."
            ),
        }


class GeminiModelGateProvider(LLMProvider):
    """OpenAI-compatible HTTP provider for Google Gemini and local `model-gate` proxies."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        fast_model: str | None = None,
        frontier_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.upstream_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.effective_api_key
        self.fast_model = fast_model or settings.fast_model
        self.frontier_model = frontier_model or settings.frontier_model
        self._client = http_client

    async def _post_chat_completions(
        self, model_id: str, messages: list[dict[str, str]]
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        if self._client is not None:
            resp = await self._client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def complete_structured(
        self,
        *,
        routing: RoutingDecision,
        stable_prefix: str,
        dynamic_suffix: str,
        prefix_hash: str,
        prefix_cache_hit: bool,
        chunks: list[GuidelineChunk],
        exemplars: list[ExemplarRecord],
        working_memory: dict[str, Any],
        item_metadata: dict[str, Any] | None = None,
    ) -> LabelDecision:
        model_id = (
            routing.model_id
            or (
                self.frontier_model
                if routing.tier == "FRONTIER_MODEL"
                else self.fast_model
            )
        )
        messages = [
            {"role": "system", "content": stable_prefix},
            {
                "role": "user",
                "content": (
                    f"{dynamic_suffix}\n\n"
                    "Return JSON with keys: label, confidence, guideline_chunk_id, reasoning."
                ),
            },
        ]
        data = await self._post_chat_completions(model_id, messages)
        content_str = data["choices"][0]["message"]["content"]
        parsed = json.loads(content_str)
        return LabelDecision(
            label=str(parsed.get("label", "UNKNOWN")).upper(),
            confidence=float(parsed.get("confidence", 0.85)),
            guideline_chunk_id=str(
                parsed.get(
                    "guideline_chunk_id",
                    chunks[0].chunk_id if chunks else "",
                )
            ),
            reasoning=str(parsed.get("reasoning", "")),
            model_tier=routing.tier,
            model_id=model_id,
            prefix_hash=prefix_hash,
            prefix_cache_hit=prefix_cache_hit,
        )

    async def judge_label(
        self,
        *,
        item_text: str,
        predicted_label: str,
        gold_label: str,
        cited_chunk: GuidelineChunk | None,
    ) -> dict[str, Any]:
        messages = [
            {
                "role": "system",
                "content": "You are a calibrated evaluation judge. Return JSON: {exact_match, citation_grounded, score, critique}.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "item_text": item_text,
                        "predicted_label": predicted_label,
                        "gold_label": gold_label,
                        "cited_chunk": cited_chunk.model_dump() if cited_chunk else None,
                    }
                ),
            },
        ]
        data = await self._post_chat_completions(self.frontier_model, messages)
        parsed = json.loads(data["choices"][0]["message"]["content"])
        return {
            "judge_model": self.frontier_model,
            "exact_match": bool(parsed.get("exact_match", False)),
            "citation_grounded": bool(parsed.get("citation_grounded", False)),
            "score": float(parsed.get("score", 0.0)),
            "critique": str(parsed.get("critique", "")),
        }


def build_llm_provider() -> LLMProvider:
    settings = get_settings()
    if settings.llm_provider.lower() == "gemini" and settings.effective_api_key:
        return GeminiModelGateProvider()
    return DeterministicMockProvider()
