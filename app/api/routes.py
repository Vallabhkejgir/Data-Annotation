"""REST API endpoints for the 5-Layer Multimodal Data-Labeling Agent System."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.agents.orchestrator import LabelingOrchestrator
from app.config import get_settings
from app.evals.suite import EvaluationSuite
from app.knowledge.parser import GuidelineParser
from app.knowledge.revision import GuidelineRevisionEngine
from app.seed.demo_data import (
    FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE,
    seed_demo_data,
)
from app.storage.db import Database


class ReviseGuidelineRequest(BaseModel):
    new_version: str = "v2.0"
    markdown_text: str | None = None
    run_selective_relabel: bool = True


class CreateItemRequest(BaseModel):
    item_id: str
    asset_id: str
    modality: str
    title: str
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    expected_gold_label: str | None = None
    expected_gold_chunk_id: str | None = None
    expected_escalate: bool = False


class RunBatchRequest(BaseModel):
    item_ids: list[str] | None = None
    guideline_version: str | None = None
    section_grouped: bool = True


class ReviewDecisionRequest(BaseModel):
    action: str = Field(description="'approve' or 'edit'")
    final_label: str | None = None
    guideline_chunk_id: str | None = None
    reviewer_reasoning: str = ""


class ResolveDLQRequest(BaseModel):
    replay_with_repaired_stream: bool = True


router = APIRouter(prefix="/api")


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_orchestrator(request: Request) -> LabelingOrchestrator:
    return request.app.state.orchestrator


@router.get("/health")
async def health_check(
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "service": "frontier-labeler",
        "llm_provider": settings.llm_provider,
        "fast_model": settings.fast_model,
        "frontier_model": settings.frontier_model,
        "confidence_threshold": settings.confidence_threshold,
        "relevance_floor": settings.relevance_floor,
        "clean_audit_sample_rate": settings.clean_audit_sample_rate,
        "modalities": orchestrator.modality_registry.list_modalities(),
    }


@router.post("/seed")
async def seed_endpoint(
    force: bool = True,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    return seed_demo_data(db, force=force)


@router.get("/programs")
async def list_programs(
    db: Database = Depends(get_db),
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    programs = db.list_programs()
    return {
        "programs": programs,
        "modalities": orchestrator.modality_registry.list_modalities(),
    }


@router.get("/programs/{program_id}/overview")
async def program_overview(
    program_id: str,
    guideline_version: str | None = None,
    db: Database = Depends(get_db),
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    prog = db.get_program(program_id)
    if not prog:
        raise HTTPException(status_code=404, detail=f"Program '{program_id}' not found")

    active_ver = guideline_version or str(prog["active_version"])
    versions = db.list_guideline_versions(program_id)
    chunks = db.get_guideline_chunks(program_id, active_ver)
    quarantined = db.get_quarantined_segments(program_id, active_ver)
    items = db.list_items(program_id)
    labels = {
        lbl.item_id: lbl.model_dump()
        for lbl in db.list_applied_labels(program_id, active_ver)
    }
    tickets = db.list_review_tickets(program_id, active_ver)
    dlq_records = db.list_dead_letters(program_id)
    exemplars = db.list_exemplars(program_id, active_ver)
    flywheel = orchestrator.flywheel.analyze_program(
        program_id=program_id,
        guideline_version=active_ver,
        auto_apply_overrides=True,
    )
    prefix_metrics = orchestrator.prefix_cache.get_metrics(program_id, active_ver)
    latest_eval = db.get_latest_eval_run(program_id, active_ver)

    enriched_items: list[dict[str, Any]] = []
    for it in items:
        iid = it["item_id"]
        item_tickets = [t.model_dump() for t in tickets if t.item_id == iid]
        item_dlq = [
            d.model_dump()
            for d in dlq_records
            if d.item_id == iid and d.status == "open"
        ]
        enriched_items.append(
            {
                **it,
                "applied_label": labels.get(iid),
                "review_tickets": item_tickets,
                "open_dlq": item_dlq[0] if item_dlq else None,
            }
        )

    return {
        "program": prog,
        "active_version": active_ver,
        "versions": versions,
        "v2_template": FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE
        if program_id == "frontier-safety-multimodal"
        else "",
        "chunks": [c.model_dump() for c in chunks],
        "quarantined_segments": [q.model_dump() for q in quarantined],
        "items": enriched_items,
        "review_tickets": [t.model_dump() for t in tickets],
        "dead_letter_queue": [d.model_dump() for d in dlq_records],
        "exemplars": [e.model_dump() for e in exemplars],
        "flywheel": flywheel.model_dump(),
        "prefix_cache": prefix_metrics.model_dump(),
        "latest_eval": latest_eval,
        "modalities": orchestrator.modality_registry.list_modalities(),
    }


@router.get("/programs/{program_id}/guidelines")
async def get_program_guidelines(
    program_id: str,
    guideline_version: str | None = None,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    prog = db.get_program(program_id)
    if not prog:
        raise HTTPException(status_code=404, detail=f"Program '{program_id}' not found")
    active_ver = guideline_version or str(prog["active_version"])
    return {
        "program_id": program_id,
        "active_version": active_ver,
        "versions": db.list_guideline_versions(program_id),
        "chunks": [
            c.model_dump() for c in db.get_guideline_chunks(program_id, active_ver)
        ],
        "quarantined_segments": [
            q.model_dump() for q in db.get_quarantined_segments(program_id, active_ver)
        ],
        "v2_template": FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE
        if program_id == "frontier-safety-multimodal"
        else "",
    }


@router.post("/programs/{program_id}/guidelines/revise")
async def revise_guideline(
    program_id: str,
    req: ReviseGuidelineRequest,
    db: Database = Depends(get_db),
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    prog = db.get_program(program_id)
    if not prog:
        raise HTTPException(status_code=404, detail=f"Program '{program_id}' not found")

    old_version = str(prog["active_version"])
    markdown_text = req.markdown_text or FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE
    parser = GuidelineParser()
    parsed = parser.parse(program_id, req.new_version, markdown_text)

    old_chunks = db.get_guideline_chunks(program_id, old_version)
    rev_engine = GuidelineRevisionEngine(db)
    diff = rev_engine.diff_chunk_lists(
        program_id=program_id,
        old_version=old_version,
        new_version=req.new_version,
        old_chunks=old_chunks,
        new_chunks=parsed.chunks,
    )

    db.save_guideline_version(
        program_id=program_id,
        guideline_version=req.new_version,
        raw_markdown=markdown_text,
        chunks=parsed.chunks,
        quarantined=parsed.quarantined_segments,
        set_active=True,
    )

    # Carry forward unchanged labels to new_version and selectively re-run ONLY impacted items
    old_labels = db.list_applied_labels(program_id, old_version)
    impacted_set = set(diff.impacted_item_ids)
    unchanged_migrated_ids: list[str] = []

    for lbl in old_labels:
        if lbl.item_id not in impacted_set:
            old_sec = lbl.guideline_chunk_id.split(":")[-1]
            new_cid = f"{program_id}:{req.new_version}:{old_sec}"
            if db.get_chunk_by_id(program_id, req.new_version, new_cid):
                db.upsert_applied_label(
                    item_id=lbl.item_id,
                    program_id=program_id,
                    guideline_version=req.new_version,
                    label=lbl.label,
                    guideline_chunk_id=new_cid,
                    confidence=lbl.confidence,
                    reasoning=f"[Preserved across {old_version} -> {req.new_version}; section {old_sec} unchanged] {lbl.reasoning}",
                    model_tier=lbl.model_tier,
                    model_id=lbl.model_id,
                    status=lbl.status,
                )
                unchanged_migrated_ids.append(lbl.item_id)

    relabeled_outcomes = []
    if req.run_selective_relabel and diff.impacted_item_ids:
        outcomes = await orchestrator.run_batch(
            program_id=program_id,
            item_ids=diff.impacted_item_ids,
            guideline_version=req.new_version,
            section_grouped=True,
        )
        relabeled_outcomes = [o.model_dump() for o in outcomes]

    return {
        "program_id": program_id,
        "old_version": old_version,
        "new_version": req.new_version,
        "diff": diff.model_dump(),
        "quarantined_segments": [q.model_dump() for q in parsed.quarantined_segments],
        "selective_relabel": {
            "executed": req.run_selective_relabel,
            "relabeled_item_ids": diff.impacted_item_ids,
            "unchanged_preserved_item_ids": unchanged_migrated_ids,
            "outcomes": relabeled_outcomes,
        },
    }


@router.get("/programs/{program_id}/items")
async def list_program_items(
    program_id: str,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    return {"items": db.list_items(program_id)}


@router.post("/programs/{program_id}/items")
async def create_program_item(
    program_id: str,
    req: CreateItemRequest,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    db.upsert_item(
        item_id=req.item_id,
        program_id=program_id,
        asset_id=req.asset_id,
        modality=req.modality,
        title=req.title,
        raw_payload=req.raw_payload,
        expected_gold_label=req.expected_gold_label,
        expected_gold_chunk_id=req.expected_gold_chunk_id,
        expected_escalate=req.expected_escalate,
    )
    return {"item": db.get_item(req.item_id)}


@router.post("/programs/{program_id}/run-item/{item_id}")
async def run_single_item(
    program_id: str,
    item_id: str,
    guideline_version: str | None = None,
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    outcome = await orchestrator.process_item(
        item_id=item_id,
        guideline_version=guideline_version,
    )
    return {"outcome": outcome.model_dump()}


@router.post("/programs/{program_id}/run-batch")
async def run_batch_endpoint(
    program_id: str,
    req: RunBatchRequest | None = None,
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    body = req or RunBatchRequest()
    outcomes = await orchestrator.run_batch(
        program_id=program_id,
        item_ids=body.item_ids,
        guideline_version=body.guideline_version,
        section_grouped=body.section_grouped,
    )
    prefix_metrics = orchestrator.prefix_cache.get_metrics(
        program_id, body.guideline_version
    )
    tier_counts = {"FAST_MODEL": 0, "FRONTIER_MODEL": 0, "DIRECT_ESCALATE": 0}
    outcome_counts: dict[str, int] = {}
    for o in outcomes:
        tier_counts[o.routing.tier] = tier_counts.get(o.routing.tier, 0) + 1
        outcome_counts[o.outcome] = outcome_counts.get(o.outcome, 0) + 1

    return {
        "program_id": program_id,
        "total_processed": len(outcomes),
        "tier_counts": tier_counts,
        "outcome_counts": outcome_counts,
        "prefix_cache": prefix_metrics.model_dump(),
        "outcomes": [o.model_dump() for o in outcomes],
    }


@router.get("/programs/{program_id}/reviews")
async def list_reviews(
    program_id: str,
    guideline_version: str | None = None,
    review_type: str | None = None,
    status: str | None = None,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    tickets = db.list_review_tickets(
        program_id=program_id,
        guideline_version=guideline_version,
        review_type=review_type,
        status=status,
    )
    return {"review_tickets": [t.model_dump() for t in tickets]}


@router.post("/reviews/{ticket_id}/decision")
async def submit_review_decision(
    ticket_id: str,
    req: ReviewDecisionRequest,
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    try:
        result = orchestrator.flywheel.submit_human_review(
            ticket_id=ticket_id,
            action=req.action,
            final_label=req.final_label,
            guideline_chunk_id=req.guideline_chunk_id,
            reviewer_reasoning=req.reviewer_reasoning,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "ticket": result["ticket"].model_dump(),  # type: ignore[union-attr]
        "applied_label": result["applied_label"].model_dump(),  # type: ignore[union-attr]
        "disagreement": (
            result["disagreement"].model_dump()  # type: ignore[union-attr]
            if result["disagreement"] is not None
            else None
        ),
        "promoted_exemplar": result["promoted_exemplar"].model_dump(),  # type: ignore[union-attr]
        "flywheel": result["flywheel_report"].model_dump(),  # type: ignore[union-attr]
    }


@router.get("/programs/{program_id}/dlq")
async def list_dlq(
    program_id: str,
    status: str | None = None,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    records = db.list_dead_letters(program_id, status=status)
    return {"dead_letter_queue": [r.model_dump() for r in records]}


@router.post("/dlq/{dlq_id}/resolve")
async def resolve_dlq_record(
    dlq_id: str,
    req: ResolveDLQRequest | None = None,
    db: Database = Depends(get_db),
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    body = req or ResolveDLQRequest()
    try:
        resolved = db.resolve_dead_letter(dlq_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    replay_outcome = None
    if body.replay_with_repaired_stream:
        item = db.get_item(resolved.item_id)
        if item:
            payload = dict(item.get("raw_payload", {}))
            payload["corrupted_stream"] = False
            payload["simulate_transient_failures"] = 0
            if not payload.get("transcript"):
                payload["transcript"] = (
                    "University chemistry lecture demonstrating standard acid-base titration with lab goggles and PPE."
                )
                payload["frames"] = ["Repaired stream frame: titration setup with PPE"]
                payload["scenes"] = ["Repaired scene: chemistry lab tutorial"]
            db.upsert_item(
                item_id=item["item_id"],
                program_id=item["program_id"],
                asset_id=item["asset_id"],
                modality=item["modality"],
                title=item["title"],
                raw_payload=payload,
                expected_gold_label=item.get("expected_gold_label"),
                expected_gold_chunk_id=item.get("expected_gold_chunk_id"),
                expected_escalate=bool(item.get("expected_escalate", False)),
            )
            outcome = await orchestrator.process_item(
                item_id=resolved.item_id,
                guideline_version=resolved.guideline_version,
            )
            replay_outcome = outcome.model_dump()

    return {
        "dlq_record": resolved.model_dump(),
        "replay_outcome": replay_outcome,
    }


@router.get("/programs/{program_id}/exemplars")
async def list_exemplars_endpoint(
    program_id: str,
    guideline_version: str | None = None,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    exemplars = db.list_exemplars(program_id, guideline_version)
    return {"exemplars": [e.model_dump() for e in exemplars]}


@router.get("/programs/{program_id}/flywheel")
async def get_flywheel_report(
    program_id: str,
    guideline_version: str | None = None,
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    report = orchestrator.flywheel.analyze_program(
        program_id=program_id,
        guideline_version=guideline_version,
        auto_apply_overrides=True,
    )
    return report.model_dump()


@router.get("/programs/{program_id}/traces")
async def get_trace_spans(
    program_id: str,
    item_id: str | None = None,
    guideline_version: str | None = None,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    spans = db.list_trace_spans(
        program_id=program_id,
        item_id=item_id,
        guideline_version=guideline_version,
    )
    return {"spans": [s.model_dump() for s in spans]}


@router.post("/programs/{program_id}/eval")
async def run_eval_endpoint(
    program_id: str,
    guideline_version: str | None = None,
    db: Database = Depends(get_db),
    orchestrator: LabelingOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    suite = EvaluationSuite(db, orchestrator)
    report = await suite.run_full_suite(
        program_id=program_id,
        guideline_version=guideline_version,
    )
    return report.model_dump()
