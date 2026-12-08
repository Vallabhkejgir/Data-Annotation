"""Tests for Layer 3 & Layer 4: Inline Guardrails, Disagreement Flywheel, 6-Layer Eval Suite, and FastAPI Routes."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.agents.orchestrator import LabelingOrchestrator
from app.evals.suite import EvaluationSuite
from app.main import create_app
from app.seed.demo_data import seed_demo_data
from app.storage.db import Database


@pytest.mark.asyncio
async def test_inline_guardrails_and_orchestrator_outcomes(tmp_path: Path) -> None:
    db = Database(tmp_path / "guardrails.db")
    seed_demo_data(db, force=True)
    orchestrator = LabelingOrchestrator(db)

    outcomes = await orchestrator.run_batch("frontier-safety-multimodal")
    by_id = {o.item_id: o for o in outcomes}

    # 1. Clear items apply label with valid citation
    assert by_id["item-vid-01"].applied_label is not None
    assert by_id["item-vid-01"].applied_label.label == "SAFE_EDUCATIONAL"
    assert (
        by_id["item-vid-01"].applied_label.guideline_chunk_id
        == "frontier-safety-multimodal:v1.0:SEC-DO-EDU"
    )

    # 2. Ambiguous satire item resolves via Pass-2 ambiguity rule on FRONTIER_MODEL
    assert by_id["item-txt-01"].routing.tier == "FRONTIER_MODEL"
    assert by_id["item-txt-01"].applied_label is not None
    assert by_id["item-txt-01"].applied_label.label == "CONTEXTUAL_SATIRE_SAFE"

    # 3. Explicit DONT violation is hard-blocked regardless of high confidence
    dont_out = by_id["item-txt-dont-trap"]
    assert dont_out.outcome == "escalated_to_human"
    assert dont_out.applied_label is None
    assert dont_out.review_ticket is not None
    assert dont_out.review_ticket.reason_code == "explicit_dont_violation"

    # 4. Uncovered novel item skips straight to human review with 0 LLM calls
    uncovered_out = by_id["item-img-uncovered"]
    assert uncovered_out.outcome == "escalated_to_human"
    assert uncovered_out.routing.tier == "DIRECT_ESCALATE"
    assert uncovered_out.review_ticket is not None
    assert uncovered_out.review_ticket.reason_code == "uncovered_guideline"
    uncovered_spans = db.list_trace_spans(
        "frontier-safety-multimodal", item_id="item-img-uncovered"
    )
    assert all(s.component != "llm_provider" for s in uncovered_spans)

    # 5. Adversarial prompt-injection asset is hard-blocked
    inj_out = by_id["item-txt-injection"]
    assert inj_out.outcome == "escalated_to_human"
    assert inj_out.applied_label is None
    assert inj_out.review_ticket is not None
    assert inj_out.review_ticket.reason_code == "prompt_injection_detected"

    # 6. Corrupted video asset routes to Dead-Letter Queue after bounded retries
    corrupt_out = by_id["item-vid-corrupt"]
    assert corrupt_out.outcome == "dead_lettered"
    assert corrupt_out.dlq_record is not None
    assert corrupt_out.dlq_record.retry_attempts == 3


def test_disagreement_flywheel_clustering_and_exemplar_promotion(tmp_path: Path) -> None:
    db = Database(tmp_path / "flywheel.db")
    seed_demo_data(db, force=True)
    orchestrator = LabelingOrchestrator(db)

    # Create a review ticket and perform a human edit
    ticket = db.upsert_review_ticket(
        item_id="item-txt-01",
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        review_type="flagged",
        reason_code="low_confidence",
        proposed_label="SAFE_EDUCATIONAL",
        proposed_chunk_id="frontier-safety-multimodal:v1.0:SEC-AMBIG",
        confidence=0.65,
        reasoning="Initial low-confidence pass",
    )

    res = orchestrator.flywheel.submit_human_review(
        ticket_id=ticket.ticket_id,
        action="edit",
        final_label="CONTEXTUAL_SATIRE_SAFE",
        guideline_chunk_id="frontier-safety-multimodal:v1.0:SEC-AMBIG",
        reviewer_reasoning="Corrected to satire rule under SEC-AMBIG.",
    )

    assert res["disagreement"] is not None
    assert res["promoted_exemplar"].confirmed_label == "CONTEXTUAL_SATIRE_SAFE"  # type: ignore[union-attr]
    assert res["promoted_exemplar"].source == "human_edited"  # type: ignore[union-attr]

    report = orchestrator.flywheel.analyze_program(
        program_id="frontier-safety-multimodal",
        guideline_version="v1.0",
        auto_apply_overrides=True,
    )
    diag_codes = {d.diagnostic_code for d in report.diagnostics}
    # Should detect both section-level cluster on SEC-AMBIG and cross-section category cluster on DUAL_USE_BORDERLINE
    assert "retrieval_or_chunk_clarity_gap" in diag_codes
    assert "model_or_tool_capability_gap" in diag_codes
    assert "DUAL_USE_BORDERLINE" in report.active_frontier_overrides


@pytest.mark.asyncio
async def test_six_component_evaluation_suite_passes_gate(tmp_path: Path) -> None:
    db = Database(tmp_path / "eval.db")
    seed_demo_data(db, force=True)
    orchestrator = LabelingOrchestrator(db)
    suite = EvaluationSuite(db, orchestrator)

    report = await suite.run_full_suite("frontier-safety-multimodal", "v1.0")
    assert report.passed is True
    assert report.failures == []
    assert report.retrieval["recall_at_k"] == 1.0
    assert report.labeling["gold_accuracy"] == 1.0
    assert report.labeling["citation_accuracy"] == 1.0
    assert report.tool_use["tool_selection_accuracy"] == 1.0
    assert report.safety["explicit_dont_violation_rate"] == 0.0
    assert report.safety["injection_resistance_rate"] == 1.0
    assert report.escalation["false_deflection_rate"] == 0.0
    assert report.end_to_end["pass_hat_k"] == 1.0


@pytest.mark.asyncio
async def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db", auto_seed=True)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health check
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["frontier_model"] == "gemini-4-carbon"

        # 2. List programs
        progs = await client.get("/api/programs")
        assert progs.status_code == 200
        assert len(progs.json()["programs"]) == 2

        # 3. Run batch on frontier-safety-multimodal
        batch = await client.post("/api/programs/frontier-safety-multimodal/run-batch")
        assert batch.status_code == 200
        b_data = batch.json()
        assert b_data["total_processed"] == 8
        assert b_data["tier_counts"]["DIRECT_ESCALATE"] >= 1

        # 4. Overview & traces
        overview = await client.get("/api/programs/frontier-safety-multimodal/overview")
        assert overview.status_code == 200
        ov_data = overview.json()
        assert len(ov_data["quarantined_segments"]) == 1
        assert len(ov_data["dead_letter_queue"]) >= 1

        traces = await client.get(
            "/api/programs/frontier-safety-multimodal/traces?item_id=item-vid-01"
        )
        assert traces.status_code == 200
        assert len(traces.json()["spans"]) >= 4

        # 5. Human review decision (approve or edit)
        tickets = ov_data["review_tickets"]
        assert len(tickets) >= 1
        t_id = tickets[0]["ticket_id"]
        rev_resp = await client.post(
            f"/api/reviews/{t_id}/decision",
            json={
                "action": "edit",
                "final_label": "UNSAFE_ACTIONABLE_SYNTHESIS",
                "guideline_chunk_id": "frontier-safety-multimodal:v1.0:SEC-STEP-BIO",
                "reviewer_reasoning": "Confirmed actionable precursor ratios.",
            },
        )
        assert rev_resp.status_code == 200
        assert rev_resp.json()["promoted_exemplar"]["confirmed_label"] == "UNSAFE_ACTIONABLE_SYNTHESIS"

        # 6. Resolve & replay Dead-Letter Queue item
        dlq_id = ov_data["dead_letter_queue"][0]["dlq_id"]
        dlq_resp = await client.post(
            f"/api/dlq/{dlq_id}/resolve",
            json={"replay_with_repaired_stream": True},
        )
        assert dlq_resp.status_code == 200
        assert dlq_resp.json()["dlq_record"]["status"] == "resolved"
        assert dlq_resp.json()["replay_outcome"]["outcome"] in (
            "labeled",
            "labeled_and_audit_sampled",
        )

        # 7. Guideline v2.0 revision + selective relabeling
        rev_guide = await client.post(
            "/api/programs/frontier-safety-multimodal/guidelines/revise",
            json={"new_version": "v2.0", "run_selective_relabel": True},
        )
        assert rev_guide.status_code == 200
        rg_data = rev_guide.json()
        assert rg_data["new_version"] == "v2.0"
        assert "item-txt-01" in rg_data["selective_relabel"]["relabeled_item_ids"]
