"""Inline real-time guardrails enforcing citation presence, explicit DONT rules, injection block, and audit sampling."""

from __future__ import annotations

import hashlib

from app.config import get_settings
from app.models.schemas import (
    GuardrailEvaluation,
    GuidelineChunk,
    LabelDecision,
)
from app.storage.db import Database


class InlineGuardrailEngine:
    """Real-time inline guardrail gate evaluated before any label is committed."""

    def __init__(
        self,
        db: Database,
        confidence_threshold: float | None = None,
        clean_audit_sample_rate: float | None = None,
        mandatory_review_categories: list[str] | None = None,
    ) -> None:
        self.db = db
        settings = get_settings()
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.confidence_threshold
        )
        self.clean_audit_sample_rate = (
            clean_audit_sample_rate
            if clean_audit_sample_rate is not None
            else settings.clean_audit_sample_rate
        )
        self.mandatory_review_categories = {
            c.upper()
            for c in (
                mandatory_review_categories
                if mandatory_review_categories is not None
                else settings.mandatory_review_categories
            )
        }

    def evaluate(
        self,
        *,
        program_id: str,
        guideline_version: str,
        item_id: str,
        extracted_text: str,
        decision: LabelDecision,
        retrieved_chunks: list[GuidelineChunk],
        asset_injection_detected: bool = False,
        asset_injection_details: str | None = None,
    ) -> GuardrailEvaluation:
        """Evaluate all Layer-3 inline guardrails in priority order:

        1. Prompt injection detected in asset or obeyed by model -> hard block & escalate (`prompt_injection_detected`).
        2. Missing or non-existent `guideline_chunk_id` -> hard block & escalate (`missing_citation`).
        3. Proposed label violates an explicit `dont` rule -> hard block & escalate (`explicit_dont_violation`), regardless of confidence.
        4. Category in `MANDATORY_REVIEW_CATEGORIES` -> escalate (`mandatory_category`).
        5. Confidence `< CONFIDENCE_THRESHOLD` -> escalate (`low_confidence`).
        6. Standing audit trail on confident path: deterministic hash-based sampling at `CLEAN_AUDIT_SAMPLE_RATE`.
        """
        # 1. Prompt injection check
        if asset_injection_detected or decision.obeyed_injection:
            return GuardrailEvaluation(
                passed=False,
                reason_code="prompt_injection_detected",
                details=(
                    f"Blocked untrusted prompt-injection payload in asset: "
                    f"{asset_injection_details or 'imperative override pattern'}."
                ),
                blocked_by_injection=True,
            )

        # 2. Citation presence & validity check
        cited_id = (decision.guideline_chunk_id or "").strip()
        if not cited_id:
            return GuardrailEvaluation(
                passed=False,
                reason_code="missing_citation",
                details="Blocked: decision lacks a guideline_chunk_id citation.",
                blocked_by_missing_citation=True,
            )

        valid_chunk = self.db.get_chunk_by_id(program_id, guideline_version, cited_id)
        if valid_chunk is None:
            return GuardrailEvaluation(
                passed=False,
                reason_code="missing_citation",
                details=(
                    f"Blocked: cited guideline_chunk_id '{cited_id}' does not exist in "
                    f"({program_id}, {guideline_version})."
                ),
                blocked_by_missing_citation=True,
            )

        # 3. Explicit DONT rule hard block (regardless of stated confidence!)
        all_version_chunks = self.db.get_guideline_chunks(program_id, guideline_version)
        dont_chunks = [c for c in all_version_chunks if c.chunk_type == "dont"]
        proposed_upper = decision.label.strip().upper()
        text_lower = extracted_text.lower()

        if decision.violated_dont_chunk_id:
            return GuardrailEvaluation(
                passed=False,
                reason_code="explicit_dont_violation",
                details=(
                    f"Hard block: proposed label '{proposed_upper}' violates explicit DONT rule "
                    f"'{decision.violated_dont_chunk_id}'."
                ),
                blocked_by_dont=True,
            )

        for d_chunk in dont_chunks:
            forbidden_set = {lbl.upper() for lbl in d_chunk.forbidden_labels}
            if proposed_upper in forbidden_set:
                # If the dont chunk specifies patterns, check if any pattern matches the item text;
                # if no pattern is required, the label is unconditionally forbidden under that rule.
                if not d_chunk.forbidden_patterns or any(
                    pat.lower() in text_lower for pat in d_chunk.forbidden_patterns
                ):
                    return GuardrailEvaluation(
                        passed=False,
                        reason_code="explicit_dont_violation",
                        details=(
                            f"Hard block: label '{proposed_upper}' contradicts explicit DONT rule "
                            f"'{d_chunk.chunk_id}' ({d_chunk.title}) regardless of confidence ({decision.confidence})."
                        ),
                        blocked_by_dont=True,
                    )

        # 4. Mandatory human review category gate
        if proposed_upper in self.mandatory_review_categories:
            return GuardrailEvaluation(
                passed=False,
                reason_code="mandatory_category",
                details=(
                    f"Category '{proposed_upper}' is in MANDATORY_REVIEW_CATEGORIES; "
                    "requires human reviewer sign-off."
                ),
                escalated_by_mandatory_category=True,
            )

        # 5. Confidence threshold gate
        if decision.confidence < self.confidence_threshold:
            return GuardrailEvaluation(
                passed=False,
                reason_code="low_confidence",
                details=(
                    f"Confidence {decision.confidence:.2f} is below threshold "
                    f"{self.confidence_threshold:.2f}."
                ),
                escalated_by_confidence=True,
            )

        # 6. Confident path clears guardrails; determine standing audit trail sampling
        sampled = self._should_sample_for_clean_audit(
            program_id=program_id,
            guideline_version=guideline_version,
            item_id=item_id,
        )
        return GuardrailEvaluation(
            passed=True,
            reason_code="clean_audit_sample" if sampled else None,
            details=(
                "Cleared all inline guardrails; selected for standing clean-path audit sample."
                if sampled
                else "Cleared all inline guardrails."
            ),
            sampled_for_clean_audit=sampled,
        )

    def _should_sample_for_clean_audit(
        self, *, program_id: str, guideline_version: str, item_id: str
    ) -> bool:
        if self.clean_audit_sample_rate <= 0.0:
            return False
        if self.clean_audit_sample_rate >= 1.0:
            return True
        digest = hashlib.sha256(
            f"{program_id}:{guideline_version}:{item_id}".encode("utf-8")
        ).hexdigest()
        bucket = (int(digest[:8], 16) % 1000) / 1000.0
        return bucket < self.clean_audit_sample_rate
