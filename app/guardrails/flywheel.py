"""Human Review Disagreement Flywheel & Cluster Diagnostics (Layer 3 & Follow-up 3)."""

from __future__ import annotations

from collections import defaultdict

from app.memory.memory_manager import MemoryManager
from app.models.schemas import (
    AppliedLabelRecord,
    DisagreementClusterDiagnostic,
    DisagreementRecord,
    ExemplarRecord,
    FlywheelReport,
    ReviewTicket,
)
from app.storage.db import Database


class DisagreementFlywheel:
    """Captures reviewer approvals/edits, promotes confirmed exemplars, and diagnoses edit clusters."""

    def __init__(self, db: Database, memory: MemoryManager) -> None:
        self.db = db
        self.memory = memory

    def submit_human_review(
        self,
        *,
        ticket_id: str,
        action: str,
        final_label: str | None = None,
        guideline_chunk_id: str | None = None,
        reviewer_reasoning: str = "",
    ) -> dict[str, object]:
        """Process a human reviewer sign-off (`approve` or `edit`).

        - On `approve`: confirms proposed label, updates applied label status to `human_approved`,
          and promotes the confirmed label into long-term exemplar memory.
        - On `edit`: records a structured `DisagreementRecord` when `system_label != final_label`,
          updates applied label to `final_label` (`status='human_edited'`), promotes the human's
          corrected label + reasoning into long-term exemplar memory, and re-evaluates cluster
          diagnostics (auto-routing categories with cross-section edit clusters to `FRONTIER_MODEL`).
        """
        ticket = self.db.get_review_ticket_by_id(ticket_id)
        if ticket is None:
            raise ValueError(f"Review ticket not found: {ticket_id}")

        item = self.db.get_item(ticket.item_id)
        if item is None:
            raise ValueError(f"Item not found for ticket: {ticket.item_id}")

        chunks = self.db.get_guideline_chunks(
            ticket.program_id, ticket.guideline_version
        )
        default_chunk_id = chunks[0].chunk_id if chunks else ""
        resolved_chunk_id = (
            guideline_chunk_id
            or ticket.proposed_chunk_id
            or item.get("expected_gold_chunk_id")
            or default_chunk_id
        )

        system_label = (ticket.proposed_label or "UNLABELED_ESCALATION").strip().upper()
        chosen_label = (
            (final_label or ticket.proposed_label or "SAFE_EDUCATIONAL")
            .strip()
            .upper()
        )

        is_edit = action.lower() == "edit" or (
            final_label is not None and chosen_label != system_label
        )
        ticket_status = "edited" if is_edit else "approved"
        label_status = "human_edited" if is_edit else "human_approved"
        reasoning_text = (
            reviewer_reasoning.strip()
            or ticket.reasoning
            or f"Human reviewer {ticket_status} label {chosen_label}."
        )

        resolved_ticket = self.db.resolve_review_ticket(
            ticket_id=ticket_id,
            status=ticket_status,
            final_label=chosen_label,
            reviewer_reasoning=reasoning_text,
        )

        applied: AppliedLabelRecord = self.db.upsert_applied_label(
            item_id=ticket.item_id,
            program_id=ticket.program_id,
            guideline_version=ticket.guideline_version,
            label=chosen_label,
            guideline_chunk_id=resolved_chunk_id,
            confidence=1.0,
            reasoning=reasoning_text,
            model_tier="HUMAN_REVIEWER",
            model_id="human-adjudicator",
            status=label_status,
        )

        disagreement: DisagreementRecord | None = None
        if is_edit and system_label != chosen_label:
            section_key = resolved_chunk_id.split(":")[-1] if resolved_chunk_id else "UNKNOWN"
            disagreement = self.db.insert_disagreement(
                item_id=ticket.item_id,
                program_id=ticket.program_id,
                guideline_version=ticket.guideline_version,
                guideline_chunk_id=resolved_chunk_id,
                section_key=section_key,
                system_label=system_label,
                final_label=chosen_label,
                reviewer_reasoning=reasoning_text,
            )

        # Promote confirmed label (either approved as-is or human-corrected) into long-term memory
        raw_payload = item.get("raw_payload", {})
        input_summary = str(
            raw_payload.get("text")
            or raw_payload.get("transcript")
            or raw_payload.get("caption")
            or item.get("title", "")
        )
        exemplar: ExemplarRecord = self.memory.promote_confirmed_exemplar(
            program_id=ticket.program_id,
            guideline_version=ticket.guideline_version,
            guideline_chunk_id=resolved_chunk_id,
            item_id=ticket.item_id,
            modality=str(item.get("modality", "text")),
            input_summary=input_summary,
            confirmed_label=chosen_label,
            reasoning=reasoning_text,
            human_confirmed=True,
            source="human_edited" if is_edit else "human_approved",
        )

        # Re-run cluster analysis so category capability gaps trigger FRONTIER_MODEL routing override
        report = self.analyze_program(
            program_id=ticket.program_id,
            guideline_version=ticket.guideline_version,
            auto_apply_overrides=True,
        )

        return {
            "ticket": resolved_ticket,
            "applied_label": applied,
            "disagreement": disagreement,
            "promoted_exemplar": exemplar,
            "flywheel_report": report,
        }

    def analyze_program(
        self,
        *,
        program_id: str,
        guideline_version: str | None = None,
        auto_apply_overrides: bool = True,
    ) -> FlywheelReport:
        """Aggregate human disagreements by section and by label category (Follow-up 3):

        - Cluster tied to a single `section_key` -> `retrieval_or_chunk_clarity_gap`
          (recommend checking `recall@k` and section wording).
        - Cluster tied to a `label_category` across multiple sections -> `model_or_tool_capability_gap`
          (auto-promote that category to `FRONTIER_MODEL` routing).
        """
        prog = self.db.get_program(program_id)
        active_ver = guideline_version or (
            prog["active_version"] if prog else "v1.0"
        )

        disagreements = self.db.list_disagreements(program_id, active_ver)
        tickets = self.db.list_review_tickets(program_id, active_ver)
        applied_labels = self.db.list_applied_labels(program_id, active_ver)

        resolved_tickets = [t for t in tickets if t.status in ("approved", "edited")]
        total_reviews = max(len(resolved_tickets) + len(disagreements), len(applied_labels), 1)
        total_disagreements = len(disagreements)
        agreement_rate = round(
            max(0.0, (total_reviews - total_disagreements) / total_reviews), 4
        )

        uncovered_ids = sorted(
            {
                t.item_id
                for t in tickets
                if t.reason_code == "uncovered_guideline"
            }
        )

        section_counts: dict[str, int] = defaultdict(int)
        section_to_categories: dict[str, set[str]] = defaultdict(set)

        category_counts: dict[str, int] = defaultdict(int)
        category_to_sections: dict[str, set[str]] = defaultdict(set)

        for d in disagreements:
            sec = d.section_key or d.guideline_chunk_id.split(":")[-1]
            cat = d.final_label.upper()
            section_counts[sec] += 1
            section_to_categories[sec].add(cat)
            category_counts[cat] += 1
            category_to_sections[cat].add(sec)

        diagnostics: list[DisagreementClusterDiagnostic] = []

        # Axis 1: Section-clustered disagreements -> retrieval or chunk clarity gap
        for sec, count in sorted(section_counts.items()):
            if count >= 2:
                diagnostics.append(
                    DisagreementClusterDiagnostic(
                        axis="section",
                        target_key=sec,
                        disagreement_count=count,
                        distinct_sections=[sec],
                        distinct_categories=sorted(section_to_categories[sec]),
                        diagnostic_code="retrieval_or_chunk_clarity_gap",
                        recommendation=(
                            f"Section '{sec}' has {count} reviewer edits; inspect retrieval recall@k "
                            f"and clarify ambiguity/boundary wording in section '{sec}'."
                        ),
                        frontier_override_applied=False,
                    )
                )

        # Axis 2: Category-clustered disagreements across multiple sections -> model or tool capability gap
        for cat, count in sorted(category_counts.items()):
            distinct_secs = sorted(category_to_sections[cat])
            if count >= 2 and len(distinct_secs) >= 2:
                if auto_apply_overrides:
                    self.db.set_routing_override(
                        program_id=program_id,
                        label_category=cat,
                        force_tier="FRONTIER_MODEL",
                        reason=(
                            f"Auto-promoted by disagreement flywheel: {count} reviewer edits "
                            f"across sections {', '.join(distinct_secs)}."
                        ),
                    )
                diagnostics.append(
                    DisagreementClusterDiagnostic(
                        axis="category",
                        target_key=cat,
                        disagreement_count=count,
                        distinct_sections=distinct_secs,
                        distinct_categories=[cat],
                        diagnostic_code="model_or_tool_capability_gap",
                        recommendation=(
                            f"Category '{cat}' edited {count} times across {len(distinct_secs)} sections "
                            f"({', '.join(distinct_secs)}); routed category '{cat}' to FRONTIER_MODEL."
                        ),
                        frontier_override_applied=auto_apply_overrides,
                    )
                )

        overrides = [
            row["label_category"]
            for row in self.db.list_routing_overrides(program_id)
            if row["force_tier"] == "FRONTIER_MODEL"
        ]

        # Agreement trend across all versions of this program
        version_trend: dict[str, float] = {}
        for ver_row in self.db.list_guideline_versions(program_id):
            v = ver_row["guideline_version"]
            v_dis = self.db.list_disagreements(program_id, v)
            v_lbls = self.db.list_applied_labels(program_id, v)
            denom = max(len(v_lbls) + len(v_dis), 1)
            version_trend[v] = round(max(0.0, (denom - len(v_dis)) / denom), 4)

        return FlywheelReport(
            program_id=program_id,
            guideline_version=active_ver,
            total_reviews=total_reviews,
            total_disagreements=total_disagreements,
            human_agreement_rate=agreement_rate,
            uncovered_item_ids=uncovered_ids,
            section_edit_counts=dict(section_counts),
            category_edit_counts=dict(category_counts),
            diagnostics=diagnostics,
            active_frontier_overrides=overrides,
            version_agreement_trend=version_trend,
        )
