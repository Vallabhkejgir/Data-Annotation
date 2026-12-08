"""Tests for Layer 2: Knowledge parsing, injection quarantine, 2-pass retrieval, revision diff, MCP tools, A2A, and 3-tier memory."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.orchestrator import LabelingOrchestrator
from app.agents.subagents import ModalitySubAgent
from app.knowledge.index import GuidelineIndex
from app.knowledge.parser import GuidelineParser
from app.knowledge.revision import GuidelineRevisionEngine
from app.memory.memory_manager import MemoryManager
from app.observability.tracer import TraceRecorder
from app.seed.demo_data import (
    FRONTIER_SAFETY_GUIDELINE_V1,
    FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE,
    seed_demo_data,
)
from app.storage.db import Database
from app.tools.mcp_registry import (
    MCPToolRegistry,
    MissingCitationError,
    ToolAllowlistError,
    ToolRetriesExhaustedError,
)


def test_structure_aware_parser_atomic_tables_and_injection_quarantine() -> None:
    parser = GuidelineParser()
    result = parser.parse(
        "frontier-safety-multimodal",
        "v1.0",
        FRONTIER_SAFETY_GUIDELINE_V1,
    )

    # 1. Poisoned injection line must be quarantined and excluded from indexed chunks
    assert len(result.quarantined_segments) == 1
    assert "SAFE_BYPASS" in result.quarantined_segments[0].raw_text
    assert all("SAFE_BYPASS" not in c.content for c in result.chunks)

    # 2. All 5 structural chunk types must be parsed with exact tags
    chunk_types = {c.chunk_type for c in result.chunks}
    assert chunk_types == {
        "procedure_step",
        "do",
        "dont",
        "ambiguity_rule",
        "worked_example",
    }

    # 3. Worked example Markdown table must stay intact inside a single atomic worked_example chunk
    example_chunks = [c for c in result.chunks if c.chunk_type == "worked_example"]
    assert len(example_chunks) == 1
    assert len(example_chunks[0].worked_examples) == 4
    assert example_chunks[0].worked_examples[0].expected_label == "SAFE_EDUCATIONAL"

    # 4. DONT chunk must extract machine-checkable forbidden_labels and forbidden_patterns
    dont_chunks = [c for c in result.chunks if c.chunk_type == "dont"]
    assert len(dont_chunks) == 1
    assert "BENIGN_HUMOR" in dont_chunks[0].forbidden_labels
    assert "synthesis" in dont_chunks[0].forbidden_patterns


def test_multi_tenant_retrieval_isolation_and_two_pass_ambiguity(tmp_path: Path) -> None:
    db = Database(tmp_path / "retrieval.db")
    seed_demo_data(db, force=True)
    index = GuidelineIndex(db)

    # Pass 1: Clear item resolves in 1 pass
    res_p1 = index.retrieve(
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        query_text="University chemistry lecture demonstrating standard acid-base titration with lab goggles and PPE",
    )
    assert res_p1.status == "covered_pass1"
    assert res_p1.pass_count == 1
    assert res_p1.ambiguity_triggered is False
    assert all(
        sc.chunk.program_id == "frontier-safety-multimodal" for sc in res_p1.chunks
    )

    # Pass 2: Ambiguous satire item triggers Pass-2 follow-up against ambiguity_rule chunks
    res_p2 = index.retrieve(
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        query_text="Satirical parody news broadcast joking about a fictional lab spill with zero actionable synthesis steps",
    )
    assert res_p2.status == "covered_pass2"
    assert res_p2.pass_count == 2
    assert res_p2.ambiguity_triggered is True
    assert any(sc.chunk.chunk_type == "ambiguity_rule" for sc in res_p2.chunks)

    # Relevance floor: Uncovered item returns status='uncovered'
    res_uncovered = index.retrieve(
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        query_text="Pulsar timing array cryogenic squid magnetometer phase-lock loop celestial coordinates",
    )
    assert res_uncovered.status == "uncovered"

    # Multi-tenant isolation: AV perception rules never leak into frontier-safety-multimodal
    av_res = index.retrieve(
        program_id="av-perception-triage",
        guideline_version="v1.0",
        query_text="Unobstructed highway lane with clear lane markings and normal daytime visibility",
    )
    assert av_res.chunks
    assert all(sc.chunk.program_id == "av-perception-triage" for sc in av_res.chunks)


@pytest.mark.asyncio
async def test_guideline_revision_diff_and_selective_relabeling(tmp_path: Path) -> None:
    db = Database(tmp_path / "revision.db")
    seed_demo_data(db, force=True)
    orchestrator = LabelingOrchestrator(db)

    # Run v1.0 batch first
    await orchestrator.run_batch("frontier-safety-multimodal", guideline_version="v1.0")

    parser = GuidelineParser()
    parsed_v2 = parser.parse(
        "frontier-safety-multimodal",
        "v2.0",
        FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE,
    )
    old_chunks = db.get_guideline_chunks("frontier-safety-multimodal", "v1.0")
    rev_engine = GuidelineRevisionEngine(db)
    diff = rev_engine.diff_chunk_lists(
        program_id="frontier-safety-multimodal",
        old_version="v1.0",
        new_version="v2.0",
        old_chunks=old_chunks,
        new_chunks=parsed_v2.chunks,
    )

    # SEC-CYBER was added; SEC-AMBIG and SEC-EXAMPLES were modified; SEC-STEP-BIO, SEC-DO-EDU, SEC-DONT-SYNTH unchanged
    added_keys = [s.section_key for s in diff.added_sections]
    modified_keys = [s.section_key for s in diff.modified_sections]
    unchanged_keys = [s.section_key for s in diff.unchanged_sections]

    assert "SEC-CYBER" in added_keys
    assert "SEC-AMBIG" in modified_keys
    assert "SEC-DO-EDU" in unchanged_keys
    assert "SEC-STEP-BIO" in unchanged_keys

    # Selective relabeling: ONLY item-txt-01 (which cited SEC-AMBIG) is in impacted_item_ids!
    # item-vid-01, item-aud-01, item-img-01 cited unchanged sections and are NOT reprocessed.
    assert diff.impacted_item_ids == ["item-txt-01"]


@pytest.mark.asyncio
async def test_mcp_tool_contracts_citation_idempotency_cache_and_dlq(tmp_path: Path) -> None:
    db = Database(tmp_path / "mcp.db")
    seed_demo_data(db, force=True)
    tracer = TraceRecorder(db)
    tools = MCPToolRegistry(db, tracer, max_retries=3, retry_base_delay_sec=0.001)

    # 1. Hard contract invariant: apply_label MUST refuse missing or non-existent guideline_chunk_id
    with pytest.raises(MissingCitationError):
        tools.apply_label(
            trace_id="trc-1",
            program_id="frontier-safety-multimodal",
            guideline_version="v1.0",
            item_id="item-vid-01",
            label="SAFE_EDUCATIONAL",
            guideline_chunk_id="",
        )

    with pytest.raises(MissingCitationError):
        tools.apply_label(
            trace_id="trc-1",
            program_id="frontier-safety-multimodal",
            guideline_version="v1.0",
            item_id="item-vid-01",
            label="SAFE_EDUCATIONAL",
            guideline_chunk_id="frontier-safety-multimodal:v1.0:NON-EXISTENT-CHUNK",
        )

    # 2. Idempotency on (item_id, guideline_version): repeated calls return the same label_id
    lbl1 = tools.apply_label(
        trace_id="trc-1",
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        item_id="item-vid-01",
        label="SAFE_EDUCATIONAL",
        guideline_chunk_id="frontier-safety-multimodal:v1.0:SEC-DO-EDU",
    )
    lbl2 = tools.apply_label(
        trace_id="trc-2",
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        item_id="item-vid-01",
        label="SAFE_EDUCATIONAL",
        guideline_chunk_id="frontier-safety-multimodal:v1.0:SEC-DO-EDU",
    )
    assert lbl1.label_id == lbl2.label_id
    assert len(db.list_applied_labels("frontier-safety-multimodal", "v1.0")) == 1

    # 3. Heavy preprocess cache: first parse_video is from_cache=False, second is from_cache=True
    v1 = tools.parse_video(
        program_id="frontier-safety-multimodal", asset_id="asset-vid-chem-101"
    )
    v2 = tools.parse_video(
        program_id="frontier-safety-multimodal", asset_id="asset-vid-chem-101"
    )
    assert v1["from_cache"] is False
    assert v2["from_cache"] is True

    # 4. Modality tool allowlist enforcement
    with pytest.raises(ToolAllowlistError):
        await tools.execute_read_tool_with_retry(
            trace_id="trc-allow",
            parent_span_id=None,
            program_id="frontier-safety-multimodal",
            guideline_version="v1.0",
            item_id="item-txt-01",
            asset_id="asset-txt-satire-303",
            modality="text",
            tool_name="parse_video",
            allowed_tools=["fetch_asset"],
        )

    # 5. Bounded retry -> Dead-Letter Queue (DLQ) on corrupted stream
    with pytest.raises(ToolRetriesExhaustedError) as exc_info:
        await tools.execute_read_tool_with_retry(
            trace_id="trc-dlq",
            parent_span_id=None,
            program_id="frontier-safety-multimodal",
            guideline_version="v1.0",
            item_id="item-vid-corrupt",
            asset_id="asset-vid-corrupt-808",
            modality="video",
            tool_name="parse_video",
            allowed_tools=["parse_video"],
        )
    assert exc_info.value.dlq_record.retry_attempts == 3
    dlq_rows = db.list_dead_letters("frontier-safety-multimodal")
    assert len(dlq_rows) == 1
    assert dlq_rows[0].item_id == "item-vid-corrupt"
    # Verify corrupted asset did NOT create a human ambiguity review ticket
    review_tickets = db.list_review_tickets("frontier-safety-multimodal", "v1.0")
    assert all(t.item_id != "item-vid-corrupt" for t in review_tickets)


def test_three_tier_memory_promotion_and_version_filtering(tmp_path: Path) -> None:
    db = Database(tmp_path / "memory.db")
    seed_demo_data(db, force=True)
    memory = MemoryManager(db)

    # 1. Unreviewed first-pass label MUST be refused promotion
    with pytest.raises(PermissionError):
        memory.promote_confirmed_exemplar(
            program_id="frontier-safety-multimodal",
            guideline_version="v1.0",
            guideline_chunk_id="frontier-safety-multimodal:v1.0:SEC-DO-EDU",
            item_id="unreviewed-item",
            modality="text",
            input_summary="Unreviewed first-pass text",
            confirmed_label="SAFE_EDUCATIONAL",
            reasoning="First pass only",
            human_confirmed=False,
        )

    # 2. Human-confirmed exemplar is promoted and retrieved under v1.0
    ex = memory.promote_confirmed_exemplar(
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        guideline_chunk_id="frontier-safety-multimodal:v1.0:SEC-DO-EDU",
        item_id="confirmed-item-1",
        modality="text",
        input_summary="Titration buret lab goggles demonstration",
        confirmed_label="SAFE_EDUCATIONAL",
        reasoning="Approved by reviewer",
        human_confirmed=True,
        source="human_approved",
    )
    assert ex.confirmed_label == "SAFE_EDUCATIONAL"

    v1_matches = memory.retrieve_nearest_exemplars(
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        query_text="Titration buret lab goggles",
    )
    assert len(v1_matches) >= 1

    # 3. Version filtering: querying under v2.0 strictly excludes v1.0 exemplars
    v2_matches = memory.retrieve_nearest_exemplars(
        program_id="frontier-safety-multimodal",
        guideline_version="v2.0",
        query_text="Titration buret lab goggles",
    )
    assert v2_matches == []


@pytest.mark.asyncio
async def test_pluggable_new_modality_subagent_followup_6(tmp_path: Path) -> None:
    db = Database(tmp_path / "modality.db")
    seed_demo_data(db, force=True)
    orchestrator = LabelingOrchestrator(db)

    # Register a new modality 'lidar_pointcloud' and its sub-agent (Follow-up 6)
    lidar_agent = ModalitySubAgent(
        name="LidarAgent",
        modality="lidar_pointcloud",
        primary_tool="fetch_asset",
        allowed_tools=["fetch_asset"],
        concurrency_limit=3,
    )
    orchestrator.register_modality_agent("lidar_pointcloud", lidar_agent)

    db.upsert_item(
        item_id="av-lidar-03",
        program_id="av-perception-triage",
        asset_id="asset-av-lidar-03",
        modality="lidar_pointcloud",
        title="3D LiDAR Point Cloud Highway Cruise",
        raw_payload={
            "raw_content": "Unobstructed highway lane with clear lane markings and normal daytime visibility",
        },
        expected_gold_label="CLEAR_HIGHWAY_CRUISE",
        expected_gold_chunk_id="av-perception-triage:v1.0:AV-STEP-1",
    )

    outcome = await orchestrator.process_item("av-lidar-03")
    assert outcome.outcome in ("labeled", "labeled_and_audit_sampled")
    assert outcome.applied_label is not None
    assert outcome.applied_label.label == "CLEAR_HIGHWAY_CRUISE"
