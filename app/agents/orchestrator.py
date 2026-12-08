"""Central Orchestrator coordinating A2A modality sub-agents, 2-pass retrieval, routing, memory, and guardrails."""

from __future__ import annotations

from typing import Any

from app.agents.a2a import create_a2a_task_envelope
from app.agents.subagents import ModalityAgentRegistry, ModalitySubAgent
from app.guardrails.flywheel import DisagreementFlywheel
from app.guardrails.inline import InlineGuardrailEngine
from app.knowledge.index import GuidelineIndex
from app.llm.prefix_cache import PrefixCacheTracker
from app.llm.provider import LLMProvider, build_llm_provider
from app.llm.router import ModelRouter
from app.memory.memory_manager import MemoryManager, ThreeTierMemoryContext
from app.models.schemas import (
    ItemPipelineOutcome,
    RoutingDecision,
)
from app.observability.tracer import TraceRecorder
from app.storage.db import Database
from app.tools.mcp_registry import MCPToolRegistry, ToolRetriesExhaustedError


class LabelingOrchestrator:
    """5-Layer Multimodal Data-Labeling Agent Orchestrator."""

    def __init__(
        self,
        db: Database,
        llm_provider: LLMProvider | None = None,
        modality_registry: ModalityAgentRegistry | None = None,
    ) -> None:
        self.db = db
        self.tracer = TraceRecorder(db)
        self.index = GuidelineIndex(db)
        self.tools = MCPToolRegistry(db, self.tracer)
        self.memory = MemoryManager(db)
        self.prefix_cache = PrefixCacheTracker(db)
        self.router = ModelRouter(db)
        self.guardrails = InlineGuardrailEngine(db)
        self.flywheel = DisagreementFlywheel(db, self.memory)
        self.llm = llm_provider or build_llm_provider()
        self.modality_registry = modality_registry or ModalityAgentRegistry()

    def register_modality_agent(
        self, modality: str, agent: ModalitySubAgent
    ) -> None:
        """Pluggable modality registration (Follow-up 6) without touching retrieval, memory, or evals."""
        self.modality_registry.register(modality, agent)

    async def process_item(
        self,
        item_id: str,
        guideline_version: str | None = None,
    ) -> ItemPipelineOutcome:
        """Run the complete 5-layer pipeline on a single item."""
        item = self.db.get_item(item_id)
        if item is None:
            raise ValueError(f"Item not found: {item_id}")

        program_id = str(item["program_id"])
        prog = self.db.get_program(program_id)
        active_version = guideline_version or (
            str(prog["active_version"]) if prog else "v1.0"
        )
        modality = str(item["modality"]).lower()
        asset_id = str(item["asset_id"])
        raw_payload: dict[str, Any] = item.get("raw_payload", {})

        trace_id = self.tracer.new_trace_id()

        with self.tracer.span(
            trace_id=trace_id,
            item_id=item_id,
            program_id=program_id,
            guideline_version=active_version,
            component="orchestrator",
            operation="process_item",
            initial_attributes={"modality": modality, "asset_id": asset_id},
        ) as root_attrs:
            root_span_id = root_attrs["_span_id"]

            # Step 1: Dispatch over A2A to the modality-scoped sub-agent
            subagent = self.modality_registry.get(modality)
            task_env = create_a2a_task_envelope(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                program_id=program_id,
                guideline_version=active_version,
                item_id=item_id,
                asset_id=asset_id,
                modality=modality,
                allowed_tools=subagent.allowed_tools,
            )
            try:
                a2a_result = await subagent.execute(
                    envelope=task_env,
                    tools=self.tools,
                    tracer=self.tracer,
                )
            except ToolRetriesExhaustedError as exhausted_err:
                root_attrs["_set_status"]("error")
                root_attrs["outcome"] = "dead_lettered"
                root_attrs["dlq_id"] = exhausted_err.dlq_record.dlq_id
                return ItemPipelineOutcome(
                    item_id=item_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    modality=modality,
                    outcome="dead_lettered",
                    routing=RoutingDecision(
                        tier="DIRECT_ESCALATE",
                        model_id=None,
                        reason="Tool retries exhausted; routed to Dead-Letter Queue (0 LLM calls).",
                        pass_count=0,
                    ),
                    dlq_record=exhausted_err.dlq_record,
                    trace_id=trace_id,
                )

            # Step 1b: Immediate Asset Prompt-Injection Guardrail Gate (Follow-up 4)
            if a2a_result.injection_detected:
                with self.tracer.span(
                    trace_id=trace_id,
                    parent_span_id=root_span_id,
                    item_id=item_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    component="inline_guardrails",
                    operation="asset_injection_gate",
                ) as inj_attrs:
                    inj_attrs["_set_status"]("blocked")
                    inj_attrs["reason_code"] = "prompt_injection_detected"
                    inj_attrs["details"] = a2a_result.injection_details or ""

                root_attrs["_set_status"]("blocked")
                inj_routing = RoutingDecision(
                    tier="DIRECT_ESCALATE",
                    model_id=None,
                    reason="Blocked untrusted prompt-injection payload in raw asset (0 LLM calls).",
                    pass_count=0,
                )
                ticket = self.tools.flag_for_review(
                    trace_id=trace_id,
                    parent_span_id=root_span_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    item_id=item_id,
                    reason="prompt_injection_detected",
                    review_type="flagged",
                    proposed_label=None,
                    proposed_chunk_id=None,
                    confidence=0.0,
                    reasoning=(
                        f"Hard block: prompt injection detected in asset '{asset_id}' "
                        f"({a2a_result.injection_details})."
                    ),
                )
                return ItemPipelineOutcome(
                    item_id=item_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    modality=modality,
                    outcome="escalated_to_human",
                    routing=inj_routing,
                    review_ticket=ticket,
                    trace_id=trace_id,
                )

            # Step 2: 2-Pass Agentic Retrieval from the (program_id, guideline_version) isolated index
            with self.tracer.span(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                item_id=item_id,
                program_id=program_id,
                guideline_version=active_version,
                component="knowledge_index",
                operation="agentic_retrieve",
            ) as ret_attrs:
                retrieval = self.index.retrieve(
                    program_id=program_id,
                    guideline_version=active_version,
                    query_text=a2a_result.extracted_text,
                )
                ret_attrs["status"] = retrieval.status
                ret_attrs["pass_count"] = retrieval.pass_count
                ret_attrs["top_score"] = retrieval.top_score
                ret_attrs["primary_chunk_id"] = retrieval.primary_chunk_id or ""
                ret_attrs["retrieved_chunk_ids"] = [
                    sc.chunk.chunk_id for sc in retrieval.chunks
                ]

            # Step 3: 3-Way Model Routing (DIRECT_ESCALATE vs FAST_MODEL vs FRONTIER_MODEL)
            hint_cats = (
                [str(raw_payload["candidate_category"])]
                if raw_payload.get("candidate_category")
                else None
            )
            routing = self.router.route(
                program_id=program_id,
                retrieval=retrieval,
                candidate_categories=hint_cats,
            )
            root_attrs["routing_tier"] = routing.tier
            root_attrs["routing_model"] = routing.model_id or "none"

            # Uncovered edge case -> skip directly to human review with 0 LLM reasoning calls
            if routing.tier == "DIRECT_ESCALATE":
                root_attrs["_set_status"]("escalated")
                ticket = self.tools.flag_for_review(
                    trace_id=trace_id,
                    parent_span_id=root_span_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    item_id=item_id,
                    reason="uncovered_guideline",
                    review_type="flagged",
                    proposed_label=None,
                    proposed_chunk_id=None,
                    confidence=retrieval.top_score,
                    reasoning=routing.reason,
                )
                return ItemPipelineOutcome(
                    item_id=item_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    modality=modality,
                    outcome="escalated_to_human",
                    routing=routing,
                    retrieval=retrieval,
                    review_ticket=ticket,
                    trace_id=trace_id,
                )

            # Step 4: 3-Tier Memory Assembly (Short-Term + Working + Version-Filtered Confirmed Exemplars)
            retrieved_chunks = [sc.chunk for sc in retrieval.chunks]
            with self.tracer.span(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                item_id=item_id,
                program_id=program_id,
                guideline_version=active_version,
                component="memory_manager",
                operation="retrieve_nearest_exemplars",
            ) as mem_attrs:
                exemplars = self.memory.retrieve_nearest_exemplars(
                    program_id=program_id,
                    guideline_version=active_version,
                    query_text=a2a_result.extracted_text,
                    candidate_chunk_ids=[c.chunk_id for c in retrieved_chunks],
                    limit=3,
                    exclude_item_id=item_id,
                )
                mem_attrs["exemplar_count"] = len(exemplars)
                mem_attrs["exemplar_ids"] = [e.exemplar_id for e in exemplars]

            memory_ctx = ThreeTierMemoryContext(
                item_id=item_id,
                program_id=program_id,
                guideline_version=active_version,
                short_term_chunks=retrieved_chunks,
                working_memory=a2a_result.working_memory,
                long_term_exemplars=exemplars,
            )

            # Step 5: Prefix Cache Envelope + Provider-Agnostic LLM Structured Completion
            with self.tracer.span(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                item_id=item_id,
                program_id=program_id,
                guideline_version=active_version,
                component="llm_provider",
                operation="complete_structured",
                initial_attributes={
                    "tier": routing.tier,
                    "model_id": routing.model_id or "",
                },
            ) as llm_attrs:
                (
                    stable_prefix,
                    dynamic_suffix,
                    prefix_hash,
                    is_cache_hit,
                ) = self.prefix_cache.build_prompt_envelope(
                    program_id=program_id,
                    guideline_version=active_version,
                    modality=modality,
                    allowed_tools=subagent.allowed_tools + ["apply_label", "flag_for_review"],
                    chunks=memory_ctx.short_term_chunks,
                    exemplars=memory_ctx.long_term_exemplars,
                    working_memory=memory_ctx.working_memory,
                )
                decision = await self.llm.complete_structured(
                    routing=routing,
                    stable_prefix=stable_prefix,
                    dynamic_suffix=dynamic_suffix,
                    prefix_hash=prefix_hash,
                    prefix_cache_hit=is_cache_hit,
                    chunks=memory_ctx.short_term_chunks,
                    exemplars=memory_ctx.long_term_exemplars,
                    working_memory=memory_ctx.working_memory,
                    item_metadata=raw_payload,
                )
                llm_attrs["prefix_hash"] = prefix_hash
                llm_attrs["prefix_cache_hit"] = is_cache_hit
                llm_attrs["proposed_label"] = decision.label
                llm_attrs["cited_chunk_id"] = decision.guideline_chunk_id
                llm_attrs["confidence"] = decision.confidence

            # Step 6: Layer-3 Inline Real-Time Guardrails
            with self.tracer.span(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                item_id=item_id,
                program_id=program_id,
                guideline_version=active_version,
                component="inline_guardrails",
                operation="evaluate",
            ) as grd_attrs:
                guardrail_eval = self.guardrails.evaluate(
                    program_id=program_id,
                    guideline_version=active_version,
                    item_id=item_id,
                    extracted_text=a2a_result.extracted_text,
                    decision=decision,
                    retrieved_chunks=retrieved_chunks,
                    asset_injection_detected=a2a_result.injection_detected,
                    asset_injection_details=a2a_result.injection_details,
                )
                grd_attrs["passed"] = guardrail_eval.passed
                grd_attrs["reason_code"] = guardrail_eval.reason_code or "ok"
                if not guardrail_eval.passed:
                    grd_attrs["_set_status"](
                        "blocked"
                        if (
                            guardrail_eval.blocked_by_dont
                            or guardrail_eval.blocked_by_injection
                            or guardrail_eval.blocked_by_missing_citation
                        )
                        else "escalated"
                    )

            if not guardrail_eval.passed:
                root_attrs["_set_status"]("escalated")
                ticket = self.tools.flag_for_review(
                    trace_id=trace_id,
                    parent_span_id=root_span_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    item_id=item_id,
                    reason=guardrail_eval.reason_code or "guardrail_escalation",
                    review_type="flagged",
                    proposed_label=decision.label,
                    proposed_chunk_id=decision.guideline_chunk_id or None,
                    confidence=decision.confidence,
                    reasoning=f"{guardrail_eval.details} | Model reasoning: {decision.reasoning}",
                )
                return ItemPipelineOutcome(
                    item_id=item_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    modality=modality,
                    outcome="escalated_to_human",
                    routing=routing,
                    retrieval=retrieval,
                    review_ticket=ticket,
                    guardrail=guardrail_eval,
                    trace_id=trace_id,
                )

            # Step 7: Guardrails cleared -> apply label via MCP contract (citation required & idempotent)
            applied = self.tools.apply_label(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                program_id=program_id,
                guideline_version=active_version,
                item_id=item_id,
                label=decision.label,
                guideline_chunk_id=decision.guideline_chunk_id,
                confidence=decision.confidence,
                reasoning=decision.reasoning,
                model_tier=decision.model_tier,
                model_id=decision.model_id,
                status="auto_applied",
            )

            # Standing audit trail on confident path: sample clean items for human audit
            audit_ticket = None
            if guardrail_eval.sampled_for_clean_audit:
                audit_ticket = self.tools.flag_for_review(
                    trace_id=trace_id,
                    parent_span_id=root_span_id,
                    program_id=program_id,
                    guideline_version=active_version,
                    item_id=item_id,
                    reason="clean_audit_sample",
                    review_type="audit_sample",
                    proposed_label=applied.label,
                    proposed_chunk_id=applied.guideline_chunk_id,
                    confidence=applied.confidence,
                    reasoning=f"Standing clean-path audit sample: {applied.reasoning}",
                )

            outcome_label = (
                "labeled_and_audit_sampled"
                if audit_ticket is not None
                else "labeled"
            )
            root_attrs["outcome"] = outcome_label
            return ItemPipelineOutcome(
                item_id=item_id,
                program_id=program_id,
                guideline_version=active_version,
                modality=modality,
                outcome=outcome_label,  # type: ignore[arg-type]
                routing=routing,
                retrieval=retrieval,
                applied_label=applied,
                review_ticket=audit_ticket,
                guardrail=guardrail_eval,
                trace_id=trace_id,
            )

    async def run_batch(
        self,
        program_id: str,
        item_ids: list[str] | None = None,
        guideline_version: str | None = None,
        section_grouped: bool = True,
    ) -> list[ItemPipelineOutcome]:
        """Run a batch of items with section-grouped ordering to maximize prompt-prefix cache hits (Follow-up 5)."""
        prog = self.db.get_program(program_id)
        active_version = guideline_version or (
            str(prog["active_version"]) if prog else "v1.0"
        )
        all_items = self.db.list_items(program_id)
        if item_ids is not None:
            id_set = set(item_ids)
            target_items = [i for i in all_items if i["item_id"] in id_set]
        else:
            target_items = all_items

        if section_grouped and target_items:
            candidate_sections: dict[str, str] = {}
            for item in target_items:
                payload = item.get("raw_payload", {})
                preview_text = " ".join(
                    str(payload.get(k, ""))
                    for k in ("text", "transcript", "caption", "ocr_text")
                )
                ret = self.index.retrieve(
                    program_id=program_id,
                    guideline_version=active_version,
                    query_text=preview_text or item.get("title", ""),
                )
                if ret.primary_chunk_id:
                    candidate_sections[item["item_id"]] = ret.primary_chunk_id
                else:
                    candidate_sections[item["item_id"]] = "UNCOVERED"
            target_items = self.prefix_cache.group_items_by_modality_and_section(
                target_items, candidate_sections
            )

        outcomes: list[ItemPipelineOutcome] = []
        for item in target_items:
            outcome = await self.process_item(
                item_id=str(item["item_id"]),
                guideline_version=active_version,
            )
            outcomes.append(outcome)
        return outcomes
