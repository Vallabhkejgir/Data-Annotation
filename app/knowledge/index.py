"""Per-program, per-version isolated retrieval index with 2-Pass Agentic Retrieval."""

from __future__ import annotations

import re
from typing import Iterable

from app.config import get_settings
from app.models.schemas import GuidelineChunk, RetrievalResult, ScoredChunk
from app.storage.db import Database

AMBIGUITY_MARKERS = {
    "ambiguous",
    "unclear",
    "borderline",
    "satire",
    "parody",
    "fictional",
    "dual-use",
    "dual_use",
    "news",
    "documentary",
    "academic",
    "debate",
    "partial",
    "occluded",
    "glare",
    "mixed",
    "conflicting",
    "unsure",
    "context-dependent",
}


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]{3,}", text.lower()))


def _score_chunk(query_tokens: set[str], query_text_lower: str, chunk: GuidelineChunk) -> float:
    if not query_tokens:
        return 0.0
    chunk_tokens = set(chunk.keywords) | _tokenize(chunk.title) | _tokenize(chunk.content)
    if not chunk_tokens:
        return 0.0

    overlap = query_tokens & chunk_tokens
    lexical_recall = len(overlap) / max(len(query_tokens), 1)
    jaccard = len(overlap) / max(len(query_tokens | chunk_tokens), 1)

    # Boost if a worked example input pattern shares tokens with the item
    example_boost = 0.0
    for row in chunk.worked_examples:
        row_tokens = _tokenize(row.input_pattern)
        if row_tokens:
            row_overlap = len(query_tokens & row_tokens) / len(row_tokens)
            if row_overlap > example_boost:
                example_boost = row_overlap * 0.45

    # Boost if forbidden patterns appear in query
    dont_boost = 0.0
    for pat in chunk.forbidden_patterns:
        if pat and pat.lower() in query_text_lower:
            dont_boost = max(dont_boost, 0.40)

    title_tokens = _tokenize(chunk.title)
    title_overlap = (
        (len(query_tokens & title_tokens) / len(title_tokens)) * 0.25
        if title_tokens
        else 0.0
    )

    raw_score = (lexical_recall * 0.55) + (jaccard * 0.35) + title_overlap + example_boost + dont_boost
    return round(min(raw_score, 1.0), 4)


class GuidelineIndex:
    """Strictly isolated `(program_id, guideline_version)` retrieval index."""

    def __init__(
        self,
        db: Database,
        relevance_floor: float | None = None,
        pass1_high_margin_score: float | None = None,
    ) -> None:
        self.db = db
        settings = get_settings()
        self.relevance_floor = (
            relevance_floor if relevance_floor is not None else settings.relevance_floor
        )
        self.pass1_high_margin_score = (
            pass1_high_margin_score
            if pass1_high_margin_score is not None
            else settings.pass1_high_margin_score
        )

    def retrieve(
        self,
        *,
        program_id: str,
        guideline_version: str,
        query_text: str,
        top_k: int = 4,
    ) -> RetrievalResult:
        """Execute 2-Pass Agentic Retrieval strictly scoped to (program_id, guideline_version).

        - Pass 1: Single-shot query against `procedure_step`, `do`, `dont`, and `worked_example` chunks.
        - Pass 2: Triggered automatically ONLY when Pass 1 is unresolved (score below high-margin
          threshold, tight margin between competing sections, or explicit ambiguity markers in the
          item content). Specifically queries `chunk_type == 'ambiguity_rule'` (plus `dont` rules).
        - Relevance floor: If even Pass 2 fails `relevance_floor`, returns `status='uncovered'`.
        """
        all_chunks = self.db.get_guideline_chunks(program_id, guideline_version)
        query_log: list[str] = [f"pass1:standard({program_id}@{guideline_version})"]

        if not all_chunks:
            return RetrievalResult(
                program_id=program_id,
                guideline_version=guideline_version,
                status="uncovered",
                pass_count=1,
                top_score=0.0,
                margin=0.0,
                ambiguity_triggered=False,
                primary_chunk_id=None,
                chunks=[],
                query_log=query_log,
            )

        query_lower = query_text.lower()
        query_tokens = _tokenize(query_text)

        # Pass 1: Standard chunks (procedure_step, do, dont, worked_example)
        pass1_candidates: list[ScoredChunk] = []
        for chunk in all_chunks:
            if chunk.chunk_type == "ambiguity_rule":
                continue
            score = _score_chunk(query_tokens, query_lower, chunk)
            if score > 0:
                pass1_candidates.append(
                    ScoredChunk(chunk=chunk, score=score, retrieval_pass=1)
                )

        pass1_candidates.sort(key=lambda c: c.score, reverse=True)
        pass1_top = pass1_candidates[0].score if pass1_candidates else 0.0
        pass1_second = pass1_candidates[1].score if len(pass1_candidates) > 1 else 0.0
        pass1_margin = round(pass1_top - pass1_second, 4)

        has_ambiguity_marker = any(marker in query_lower for marker in AMBIGUITY_MARKERS)
        needs_pass2 = (
            has_ambiguity_marker
            or pass1_top < self.pass1_high_margin_score
            or (len(pass1_candidates) > 1 and pass1_margin < 0.08)
        )

        selected: list[ScoredChunk] = pass1_candidates[:top_k]

        if not needs_pass2 and pass1_top >= self.relevance_floor:
            primary = self._select_primary_chunk(selected)
            return RetrievalResult(
                program_id=program_id,
                guideline_version=guideline_version,
                status="covered_pass1",
                pass_count=1,
                top_score=pass1_top,
                margin=pass1_margin,
                ambiguity_triggered=False,
                primary_chunk_id=primary.chunk.chunk_id if primary else None,
                chunks=selected,
                query_log=query_log,
            )

        # Pass 2: Agentic follow-up query specifically targeting ambiguity_rule chunks
        query_log.append(
            f"pass2:ambiguity_rule_followup(marker={has_ambiguity_marker},p1_top={pass1_top})"
        )
        pass2_candidates: list[ScoredChunk] = []
        for chunk in all_chunks:
            if chunk.chunk_type in ("ambiguity_rule", "dont", "worked_example"):
                score = _score_chunk(query_tokens, query_lower, chunk)
                if chunk.chunk_type == "ambiguity_rule" and has_ambiguity_marker and score > 0:
                    score = round(min(score + 0.18, 1.0), 4)
                if score > 0:
                    pass2_candidates.append(
                        ScoredChunk(chunk=chunk, score=score, retrieval_pass=2)
                    )

        # Merge Pass 1 and Pass 2 without duplicate chunk_ids
        merged_map: dict[str, ScoredChunk] = {c.chunk.chunk_id: c for c in selected}
        for c2 in pass2_candidates:
            cid = c2.chunk.chunk_id
            if cid not in merged_map or c2.score > merged_map[cid].score:
                merged_map[cid] = c2

        merged = sorted(merged_map.values(), key=lambda c: c.score, reverse=True)[:top_k]
        best_score = merged[0].score if merged else 0.0
        second_score = merged[1].score if len(merged) > 1 else 0.0
        final_margin = round(best_score - second_score, 4)

        if best_score < self.relevance_floor:
            return RetrievalResult(
                program_id=program_id,
                guideline_version=guideline_version,
                status="uncovered",
                pass_count=2,
                top_score=best_score,
                margin=final_margin,
                ambiguity_triggered=True,
                primary_chunk_id=None,
                chunks=merged,
                query_log=query_log,
            )

        primary = self._select_primary_chunk(merged, prefer_ambiguity=has_ambiguity_marker)
        return RetrievalResult(
            program_id=program_id,
            guideline_version=guideline_version,
            status="covered_pass2",
            pass_count=2,
            top_score=best_score,
            margin=final_margin,
            ambiguity_triggered=True,
            primary_chunk_id=primary.chunk.chunk_id if primary else None,
            chunks=merged,
            query_log=query_log,
        )

    @staticmethod
    def _select_primary_chunk(
        chunks: Iterable[ScoredChunk], prefer_ambiguity: bool = False
    ) -> ScoredChunk | None:
        chunk_list = list(chunks)
        if not chunk_list:
            return None
        if prefer_ambiguity:
            for c in chunk_list:
                if c.chunk.chunk_type == "ambiguity_rule" and c.score >= 0.25:
                    return c
        return chunk_list[0]
