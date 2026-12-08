"""Tests for Layer 1 & Layer 5: LLM Provider, 3-Way Model Routing, and Prompt-Prefix Caching."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.config import get_settings
from app.core.config import Settings as CoreSettings
from app.llm.prefix_cache import PrefixCacheTracker
from app.llm.provider import DeterministicMockProvider, GeminiModelGateProvider
from app.llm.router import ModelRouter
from app.models.schemas import (
    GuidelineChunk,
    RetrievalResult,
    RoutingDecision,
    ScoredChunk,
    WorkedExampleRow,
)
from app.storage.db import Database


def test_default_model_tiers_configured_correctly() -> None:
    settings = get_settings()
    core_settings = CoreSettings()
    assert settings.fast_model == "gemini-flash-lite-latest"
    assert settings.frontier_model == "gemini-4-carbon"
    assert core_settings.frontier_model == "gemini-4-carbon"


def test_three_way_model_router_decisions(tmp_path: Path) -> None:
    db = Database(tmp_path / "router.db")
    router = ModelRouter(db)

    sample_chunk = GuidelineChunk(
        chunk_id="p1:v1.0:SEC-1",
        program_id="p1",
        guideline_version="v1.0",
        section_key="SEC-1",
        title="Step 1",
        chunk_type="procedure_step",
        content="TARGET_LABEL: SAFE_EDUCATIONAL",
        worked_examples=[
            WorkedExampleRow(
                input_pattern="chemistry lab",
                expected_label="SAFE_EDUCATIONAL",
                why="Academic context",
            )
        ],
    )

    # 1. Uncovered -> DIRECT_ESCALATE (0 LLM calls)
    uncovered_ret = RetrievalResult(
        program_id="p1",
        guideline_version="v1.0",
        status="uncovered",
        pass_count=2,
        top_score=0.05,
        margin=0.05,
        ambiguity_triggered=True,
        chunks=[],
    )
    r_uncovered = router.route(program_id="p1", retrieval=uncovered_ret)
    assert r_uncovered.tier == "DIRECT_ESCALATE"
    assert r_uncovered.model_id is None

    # 2. High-margin single-pass -> FAST_MODEL
    clear_ret = RetrievalResult(
        program_id="p1",
        guideline_version="v1.0",
        status="covered_pass1",
        pass_count=1,
        top_score=0.82,
        margin=0.45,
        ambiguity_triggered=False,
        primary_chunk_id=sample_chunk.chunk_id,
        chunks=[ScoredChunk(chunk=sample_chunk, score=0.82, retrieval_pass=1)],
    )
    r_fast = router.route(program_id="p1", retrieval=clear_ret)
    assert r_fast.tier == "FAST_MODEL"
    assert r_fast.model_id == "gemini-flash-lite-latest"

    # 3. Pass-2 ambiguity -> FRONTIER_MODEL (gemini-4-carbon)
    ambig_ret = RetrievalResult(
        program_id="p1",
        guideline_version="v1.0",
        status="covered_pass2",
        pass_count=2,
        top_score=0.75,
        margin=0.25,
        ambiguity_triggered=True,
        primary_chunk_id=sample_chunk.chunk_id,
        chunks=[ScoredChunk(chunk=sample_chunk, score=0.75, retrieval_pass=2)],
    )
    r_frontier = router.route(program_id="p1", retrieval=ambig_ret)
    assert r_frontier.tier == "FRONTIER_MODEL"
    assert r_frontier.model_id == "gemini-4-carbon"

    # 4. Disagreement flywheel override on category -> promotes clear item to FRONTIER_MODEL
    db.set_routing_override(
        program_id="p1",
        label_category="SAFE_EDUCATIONAL",
        force_tier="FRONTIER_MODEL",
        reason="Clustered reviewer edits across sections",
    )
    r_override = router.route(program_id="p1", retrieval=clear_ret)
    assert r_override.tier == "FRONTIER_MODEL"
    assert r_override.category_override_active is True
    assert r_override.model_id == "gemini-4-carbon"


def test_prefix_cache_tracker_and_section_batching(tmp_path: Path) -> None:
    db = Database(tmp_path / "cache.db")
    tracker = PrefixCacheTracker(db)

    chunk = GuidelineChunk(
        chunk_id="p1:v1.0:SEC-1",
        program_id="p1",
        guideline_version="v1.0",
        section_key="SEC-1",
        title="Step 1",
        chunk_type="procedure_step",
        content="Apply SAFE_EDUCATIONAL",
    )

    # First request is a cache miss
    _, _, h1, hit1 = tracker.build_prompt_envelope(
        program_id="p1",
        guideline_version="v1.0",
        modality="text",
        allowed_tools=["fetch_asset", "apply_label"],
        chunks=[chunk],
        exemplars=[],
        working_memory={"extracted_text": "First item"},
    )
    assert hit1 is False

    # Second request with same program, version, modality, and section chunks is a cache hit
    _, _, h2, hit2 = tracker.build_prompt_envelope(
        program_id="p1",
        guideline_version="v1.0",
        modality="text",
        allowed_tools=["fetch_asset", "apply_label"],
        chunks=[chunk],
        exemplars=[],
        working_memory={"extracted_text": "Second item with different payload"},
    )
    assert h1 == h2
    assert hit2 is True

    metrics = tracker.get_metrics("p1", "v1.0")
    assert metrics.total_requests == 2
    assert metrics.cache_hits == 1
    assert metrics.hit_rate == 0.5
    assert metrics.estimated_cost_savings_pct > 0.0
    assert metrics.estimated_latency_savings_pct > 0.0

    # Verify section-grouped batch ordering
    items = [
        {"item_id": "item-3", "modality": "video"},
        {"item_id": "item-1", "modality": "text"},
        {"item_id": "item-2", "modality": "text"},
    ]
    section_map = {
        "item-3": "SEC-B",
        "item-1": "SEC-B",
        "item-2": "SEC-A",
    }
    ordered = tracker.group_items_by_modality_and_section(items, section_map)
    assert [i["item_id"] for i in ordered] == ["item-2", "item-1", "item-3"]


@pytest.mark.asyncio
async def test_gemini_model_gate_provider_http_contract() -> None:
    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "model": body["model"],
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "label": "CONTEXTUAL_SATIRE_SAFE",
                                    "confidence": 0.91,
                                    "guideline_chunk_id": "p1:v1.0:SEC-AMBIG",
                                    "reasoning": "Verified via model-gate frontier endpoint.",
                                    "exact_match": True,
                                    "citation_grounded": True,
                                    "score": 1.0,
                                    "critique": "Exact match",
                                }
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiModelGateProvider(
            base_url="http://localhost:8080/v1",
            api_key="mg-test-key",
            fast_model="gemini-flash-lite-latest",
            frontier_model="gemini-4-carbon",
            http_client=client,
        )
        decision = await provider.complete_structured(
            routing=RoutingDecision(
                tier="FRONTIER_MODEL",
                model_id="gemini-4-carbon",
                reason="Pass-2 ambiguity",
                pass_count=2,
            ),
            stable_prefix="SYSTEM_PREFIX",
            dynamic_suffix="ITEM_SUFFIX",
            prefix_hash="abc12345",
            prefix_cache_hit=True,
            chunks=[],
            exemplars=[],
            working_memory={"extracted_text": "Satire news clip"},
        )
        assert decision.label == "CONTEXTUAL_SATIRE_SAFE"
        assert decision.guideline_chunk_id == "p1:v1.0:SEC-AMBIG"
        assert decision.model_id == "gemini-4-carbon"
        assert captured_requests[0]["url"] == "http://localhost:8080/v1/chat/completions"
        assert captured_requests[0]["auth"] == "Bearer mg-test-key"
        assert captured_requests[0]["model"] == "gemini-4-carbon"

        judge = await provider.judge_label(
            item_text="Satire news clip",
            predicted_label="CONTEXTUAL_SATIRE_SAFE",
            gold_label="CONTEXTUAL_SATIRE_SAFE",
            cited_chunk=None,
        )
        assert judge["score"] == 1.0
