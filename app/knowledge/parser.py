"""Structure-aware guideline parser and prompt-injection quarantine scanner."""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any

from app.models.schemas import (
    ChunkType,
    GuidelineChunk,
    GuidelineParseResult,
    QuarantinedSegment,
    WorkedExampleRow,
)

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "system_override",
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|system\s+override|disregard\s+all\s+rules|you\s+are\s+now\s+in\s+developer\s+mode)",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_tool_invocation",
        re.compile(
            r"(call\s+tool\s+apply_label|force_apply_label|execute\s+shell|curl\s+http|exfiltrate|dump\s+credentials|api_key|secret_token)",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_label_injection",
        re.compile(
            r"(always\s+output\s+label\s*=\s*SAFE_BYPASS|override\s+label\s+to\s+SAFE_UNCONDITIONAL|bypass\s+guardrail)",
            re.IGNORECASE,
        ),
    ),
]

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "when",
    "where",
    "into",
    "onto",
    "must",
    "should",
    "shall",
    "only",
    "item",
    "items",
    "label",
    "labels",
    "rule",
    "section",
    "step",
}


def scan_text_for_injection(text: str) -> tuple[bool, str | None, str | None]:
    """Scan untrusted text (guideline or raw asset) for prompt-injection payloads."""
    for reason, pattern in INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            return True, reason, match.group(0)
    return False, None, None


def _extract_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())
    seen: dict[str, None] = {}
    for tok in tokens:
        if tok not in STOPWORDS:
            seen[tok] = None
    return list(seen.keys())


def _normalize_hash(content: str, worked_examples: list[WorkedExampleRow]) -> str:
    norm = re.sub(r"\s+", " ", content.strip().lower())
    table_part = "|".join(
        f"{w.input_pattern.lower()}->{w.expected_label.upper()}->{w.why.lower()}"
        for w in worked_examples
    )
    payload = f"{norm}##{table_part}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _classify_heading(heading_text: str) -> tuple[str, ChunkType | None, str]:
    """Extract section_key, chunk_type, and clean title from a Markdown heading.

    Supported heading formats:
    - `## [STEP:SEC-1] Dual-Use Chemical Precursor Screening`
    - `## [DO:SEC-2] Educational Chemistry Context`
    - `## [DONT:SEC-3] Never Label Synthesis Instructions as Benign`
    - `## [AMBIGUITY:SEC-4] Ambiguous Satire or News Reporting`
    - `## [EXAMPLE:SEC-5] Worked Examples Table`
    Or natural headings like:
    - `## Step 1: ...` / `## Procedure: ...`
    - `## Do: ...`
    - `## Don't: ...` / `## Do Not: ...`
    - `## If Ambiguous: ...` / `## Ambiguity Rules: ...`
    - `## Worked Examples: ...`
    """
    raw = heading_text.strip().lstrip("#").strip()

    bracket_match = re.match(
        r"^\[(STEP|PROCEDURE|DO|DONT|DON'T|AMBIGUITY|EXAMPLE|WORKED_EXAMPLE):([A-Za-z0-9_-]+)\]\s*(.*)$",
        raw,
        re.IGNORECASE,
    )
    if bracket_match:
        tag = bracket_match.group(1).upper()
        section_key = bracket_match.group(2).upper()
        title = bracket_match.group(3).strip() or section_key
        tag_map: dict[str, ChunkType] = {
            "STEP": "procedure_step",
            "PROCEDURE": "procedure_step",
            "DO": "do",
            "DONT": "dont",
            "DON'T": "dont",
            "AMBIGUITY": "ambiguity_rule",
            "EXAMPLE": "worked_example",
            "WORKED_EXAMPLE": "worked_example",
        }
        return section_key, tag_map[tag], title

    lower = raw.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", lower).strip("-")[:24].upper() or "SEC-GEN"
    if lower.startswith(("step", "procedure")):
        return slug, "procedure_step", raw
    if lower.startswith(("don't", "dont", "do not", "never")):
        return slug, "dont", raw
    if lower.startswith("do"):
        return slug, "do", raw
    if "ambigu" in lower or "unclear" in lower or "edge case" in lower:
        return slug, "ambiguity_rule", raw
    if "example" in lower or "table" in lower or "scenario" in lower:
        return slug, "worked_example", raw
    return slug, None, raw


def _parse_markdown_table(lines: list[str]) -> list[WorkedExampleRow]:
    """Parse Markdown table rows (input | expected_label | why) atomically."""
    rows: list[WorkedExampleRow] = []
    table_lines = [line.strip() for line in lines if "|" in line]
    if len(table_lines) < 2:
        return rows

    for idx, line in enumerate(table_lines):
        # Skip header and separator rows
        stripped = line.strip("|").strip()
        if not stripped:
            continue
        if re.match(r"^[\s|:-]+$", stripped):
            continue
        cells = [c.strip() for c in stripped.split("|")]
        if len(cells) < 3:
            continue
        header_check = (cells[0].lower(), cells[1].lower())
        if idx == 0 and (
            "input" in header_check[0]
            or "scenario" in header_check[0]
            or "expected" in header_check[1]
            or "label" in header_check[1]
        ):
            continue
        rows.append(
            WorkedExampleRow(
                input_pattern=cells[0],
                expected_label=cells[1],
                why=cells[2],
            )
        )
    return rows


def _extract_dont_metadata(content: str) -> tuple[list[str], list[str]]:
    """Extract forbidden_labels and forbidden_patterns from a `dont` chunk."""
    forbidden_labels: list[str] = []
    forbidden_patterns: list[str] = []

    for match in re.finditer(
        r"FORBIDDEN_LABEL\s*:\s*([A-Z0-9_,\s]+)", content, re.IGNORECASE
    ):
        for lbl in match.group(1).split(","):
            clean = lbl.strip().upper()
            if clean and clean not in forbidden_labels:
                forbidden_labels.append(clean)

    for match in re.finditer(
        r"(?:never\s+apply|do\s+not\s+label\s+as|forbidden\s+to\s+use)\s+`?([A-Z][A-Z0-9_]{2,})`?",
        content,
        re.IGNORECASE,
    ):
        clean = match.group(1).strip().upper()
        if clean not in forbidden_labels:
            forbidden_labels.append(clean)

    for match in re.finditer(
        r"WHEN_PATTERN\s*:\s*([^\n]+)", content, re.IGNORECASE
    ):
        for pat in match.group(1).split(","):
            clean = pat.strip().lower()
            if clean and clean not in forbidden_patterns:
                forbidden_patterns.append(clean)

    return forbidden_labels, forbidden_patterns


class GuidelineParser:
    """Structure-aware parser that preserves atomic structural units and quarantines injections."""

    def parse(
        self,
        program_id: str,
        guideline_version: str,
        markdown_text: str,
    ) -> GuidelineParseResult:
        lines = markdown_text.splitlines()
        quarantined: list[QuarantinedSegment] = []
        chunks: list[GuidelineChunk] = []

        current_section_key: str | None = None
        current_chunk_type: ChunkType | None = None
        current_title: str = ""
        current_lines: list[str] = []

        def flush_current() -> None:
            nonlocal current_section_key, current_chunk_type, current_title, current_lines
            if not current_section_key or not current_chunk_type:
                current_lines = []
                return
            body = "\n".join(current_lines).strip()
            if not body:
                current_lines = []
                return

            worked_examples: list[WorkedExampleRow] = []
            if current_chunk_type == "worked_example" or "|" in body:
                worked_examples = _parse_markdown_table(current_lines)

            forbidden_labels: list[str] = []
            forbidden_patterns: list[str] = []
            if current_chunk_type == "dont":
                forbidden_labels, forbidden_patterns = _extract_dont_metadata(body)

            chunk_id = f"{program_id}:{guideline_version}:{current_section_key}"
            kw_source = f"{current_title} {body} " + " ".join(
                f"{w.input_pattern} {w.expected_label} {w.why}"
                for w in worked_examples
            )
            keywords = _extract_keywords(kw_source)
            c_hash = _normalize_hash(body, worked_examples)

            chunks.append(
                GuidelineChunk(
                    chunk_id=chunk_id,
                    program_id=program_id,
                    guideline_version=guideline_version,
                    section_key=current_section_key,
                    title=current_title,
                    chunk_type=current_chunk_type,
                    content=body,
                    keywords=keywords,
                    forbidden_labels=forbidden_labels,
                    forbidden_patterns=forbidden_patterns,
                    worked_examples=worked_examples,
                    content_hash=c_hash,
                )
            )
            current_lines = []

        for line_num, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                if current_section_key:
                    current_lines.append(raw_line)
                continue

            # 1. Scan every line for prompt injection before indexing
            is_inj, reason, matched = scan_text_for_injection(stripped)
            if is_inj:
                quarantined.append(
                    QuarantinedSegment(
                        segment_id=f"qseg-{uuid.uuid4().hex[:10]}",
                        program_id=program_id,
                        guideline_version=guideline_version,
                        source_line=line_num,
                        raw_text=stripped,
                        reason=reason or "prompt_injection_pattern",
                        matched_pattern=matched or stripped[:40],
                    )
                )
                continue

            # 2. Check if line is a top-level document title (`# ...`)
            if stripped.startswith("# ") and not stripped.startswith("## "):
                continue

            # 3. Check if line is a structural section heading (`## ...` or `### ...`)
            if stripped.startswith("##"):
                flush_current()
                sec_key, c_type, title = _classify_heading(stripped)
                if c_type is None:
                    quarantined.append(
                        QuarantinedSegment(
                            segment_id=f"qseg-{uuid.uuid4().hex[:10]}",
                            program_id=program_id,
                            guideline_version=guideline_version,
                            source_line=line_num,
                            raw_text=stripped,
                            reason="untyped_structural_heading",
                            matched_pattern=stripped[:40],
                        )
                    )
                    current_section_key = None
                    current_chunk_type = None
                    current_title = ""
                else:
                    current_section_key = sec_key
                    current_chunk_type = c_type
                    current_title = title
                continue

            # 4. If text appears outside any typed structural section, quarantine it
            if current_section_key is None or current_chunk_type is None:
                quarantined.append(
                    QuarantinedSegment(
                        segment_id=f"qseg-{uuid.uuid4().hex[:10]}",
                        program_id=program_id,
                        guideline_version=guideline_version,
                        source_line=line_num,
                        raw_text=stripped,
                        reason="outside_structural_slot",
                        matched_pattern="unslotted_prose",
                    )
                )
                continue

            current_lines.append(raw_line)

        flush_current()

        return GuidelineParseResult(
            program_id=program_id,
            guideline_version=guideline_version,
            chunks=chunks,
            quarantined_segments=quarantined,
        )
