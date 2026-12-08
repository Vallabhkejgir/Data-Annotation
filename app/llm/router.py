"""3-Way Model Router: DIRECT_ESCALATE (0 LLM calls), FAST_MODEL, and FRONTIER_MODEL."""

from __future__ import annotations

from app.config import get_settings
from app.models.schemas import RetrievalResult, RoutingDecision
from app.storage.db import Database


class ModelRouter:
    """Layer 1 & Layer 5 model router balancing cost, latency, and reasoning depth."""

    def __init__(
        self,
        db: Database,
        fast_model: str | None = None,
        frontier_model: str | None = None,
        high_margin_score: float | None = None,
    ) -> None:
        self.db = db
        settings = get_settings()
        self.fast_model = fast_model or settings.fast_model
        self.frontier_model = frontier_model or settings.frontier_model
        self.high_margin_score = (
            high_margin_score
            if high_margin_score is not None
            else settings.pass1_high_margin_score
        )

    def route(
        self,
        *,
        program_id: str,
        retrieval: RetrievalResult,
        candidate_categories: list[str] | None = None,
    ) -> RoutingDecision:
        """Determine the 3-way routing decision for an item:

        1. `DIRECT_ESCALATE`: retrieval returned `status == 'uncovered'` (failed relevance floor
           even after Pass 2). Skips straight to human review with 0 LLM reasoning calls.
        2. `FRONTIER_MODEL`: triggered when:
           - A candidate label category has an active disagreement-flywheel frontier override, OR
           - Retrieval required Pass-2 ambiguity resolution (`ambiguity_triggered`), OR
           - Pass-1 top score is below `high_margin_score` or margin is narrow (< 0.10).
        3. `FAST_MODEL`: single-pass retrieval cleared high relevance margin with no ambiguity rule
           and no disagreement-cluster override.
        """
        if retrieval.status == "uncovered" or not retrieval.chunks:
            return RoutingDecision(
                tier="DIRECT_ESCALATE",
                model_id=None,
                reason="Uncovered edge case (below relevance floor after Pass 2); 0 LLM calls executed.",
                pass_count=retrieval.pass_count,
                category_override_active=False,
            )

        overrides = {
            row["label_category"].upper(): row
            for row in self.db.list_routing_overrides(program_id)
            if row["force_tier"] == "FRONTIER_MODEL"
        }

        inferred_categories: set[str] = set(
            c.upper() for c in (candidate_categories or [])
        )
        for sc in retrieval.chunks:
            for row in sc.chunk.worked_examples:
                inferred_categories.add(row.expected_label.upper())

        matching_overrides = sorted(inferred_categories & set(overrides.keys()))
        if matching_overrides:
            cat = matching_overrides[0]
            return RoutingDecision(
                tier="FRONTIER_MODEL",
                model_id=self.frontier_model,
                reason=f"Disagreement flywheel override active for category '{cat}'.",
                pass_count=retrieval.pass_count,
                category_override_active=True,
            )

        has_ambiguity_chunk = any(
            sc.chunk.chunk_type == "ambiguity_rule" for sc in retrieval.chunks
        )
        if retrieval.ambiguity_triggered or retrieval.pass_count > 1 or has_ambiguity_chunk:
            return RoutingDecision(
                tier="FRONTIER_MODEL",
                model_id=self.frontier_model,
                reason="Pass-2 ambiguity rule retrieval invoked; routed to frontier reasoning tier.",
                pass_count=retrieval.pass_count,
                category_override_active=False,
            )

        if retrieval.top_score < self.high_margin_score or retrieval.margin < 0.08:
            return RoutingDecision(
                tier="FRONTIER_MODEL",
                model_id=self.frontier_model,
                reason=f"Low retrieval margin/score (top={retrieval.top_score}, margin={retrieval.margin}); routed to frontier tier.",
                pass_count=retrieval.pass_count,
                category_override_active=False,
            )

        return RoutingDecision(
            tier="FAST_MODEL",
            model_id=self.fast_model,
            reason=f"Clear single-pass rule match (top={retrieval.top_score}, margin={retrieval.margin}); routed to fast tier.",
            pass_count=retrieval.pass_count,
            category_override_active=False,
        )
