"""3-Tier Memory Manager enforcing confirmed-only exemplar promotion and strict version filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.models.schemas import ExemplarRecord, GuidelineChunk
from app.storage.db import Database


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]{3,}", text.lower()))


@dataclass
class ThreeTierMemoryContext:
    """In-flight 3-tier memory state for a single item pass."""

    item_id: str
    program_id: str
    guideline_version: str
    short_term_chunks: list[GuidelineChunk] = field(default_factory=list)
    working_memory: dict[str, Any] = field(default_factory=dict)
    long_term_exemplars: list[ExemplarRecord] = field(default_factory=list)


class MemoryManager:
    """Manages short-term, working, and confirmed long-term exemplar memory."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def retrieve_nearest_exemplars(
        self,
        *,
        program_id: str,
        guideline_version: str,
        query_text: str,
        candidate_chunk_ids: list[str] | None = None,
        limit: int = 3,
        exclude_item_id: str | None = None,
    ) -> list[ExemplarRecord]:
        """Retrieve the 2-3 nearest confirmed exemplars strictly filtered to `(program_id, guideline_version)`.

        Outdated exemplars from prior guideline versions are strictly excluded so a revised rule
        is never silently outvoted by an old exemplar.
        """
        version_exemplars = self.db.list_exemplars(program_id, guideline_version)
        if not version_exemplars:
            return []

        q_tokens = _tokens(query_text)
        chunk_filter = set(candidate_chunk_ids or [])

        scored: list[tuple[float, ExemplarRecord]] = []
        for ex in version_exemplars:
            if exclude_item_id and ex.item_id == exclude_item_id:
                continue
            ex_tokens = _tokens(f"{ex.input_summary} {ex.confirmed_label} {ex.reasoning}")
            overlap = (
                len(q_tokens & ex_tokens) / max(len(q_tokens), 1)
                if q_tokens and ex_tokens
                else 0.0
            )
            section_bonus = (
                0.35 if chunk_filter and ex.guideline_chunk_id in chunk_filter else 0.0
            )
            human_edit_bonus = 0.10 if ex.source == "human_edited" else 0.0
            score = overlap + section_bonus + human_edit_bonus
            scored.append((score, ex))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ex for _, ex in scored[: min(max(limit, 1), 3)]]

    def promote_confirmed_exemplar(
        self,
        *,
        program_id: str,
        guideline_version: str,
        guideline_chunk_id: str,
        item_id: str,
        modality: str,
        input_summary: str,
        confirmed_label: str,
        reasoning: str,
        human_confirmed: bool,
        source: Literal["human_approved", "human_edited", "seeded_gold"] = "human_approved",
    ) -> ExemplarRecord:
        """Promote a label into long-term exemplar memory ONLY after human confirmation.

        Hard invariant:
        - Unreviewed first-pass labels (`human_confirmed=False`) MUST NEVER enter long-term memory.
        """
        if not human_confirmed:
            raise PermissionError(
                "Memory invariant violation: unreviewed first-pass labels cannot be promoted to long-term exemplar memory."
            )
        if not guideline_chunk_id or not guideline_chunk_id.strip():
            raise ValueError(
                "Memory invariant violation: exemplar must cite a valid guideline_chunk_id."
            )
        return self.db.insert_exemplar(
            program_id=program_id,
            guideline_version=guideline_version,
            guideline_chunk_id=guideline_chunk_id,
            item_id=item_id,
            modality=modality,
            input_summary=input_summary,
            confirmed_label=confirmed_label.strip().upper(),
            reasoning=reasoning,
            source=source,
        )
