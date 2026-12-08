"""Data contracts and Pydantic v2 models for Frontier Labeler."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

ChunkType = Literal[
    "procedure_step",
    "do",
    "dont",
    "ambiguity_rule",
    "worked_example",
]


class WorkedExampleRow(BaseModel):
    input_pattern: str
    expected_label: str
    why: str


class GuidelineChunk(BaseModel):
    chunk_id: str
    program_id: str
    guideline_version: str
    section_key: str
    title: str
    chunk_type: ChunkType
    content: str
    keywords: list[str] = Field(default_factory=list)
    forbidden_labels: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    worked_examples: list[WorkedExampleRow] = Field(default_factory=list)
    content_hash: str = ""


class QuarantinedSegment(BaseModel):
    segment_id: str
    program_id: str
    guideline_version: str
    source_line: int
    raw_text: str
    reason: str
    matched_pattern: str


class GuidelineParseResult(BaseModel):
    program_id: str
    guideline_version: str
    chunks: list[GuidelineChunk]
    quarantined_segments: list[QuarantinedSegment] = Field(default_factory=list)


class SectionChange(BaseModel):
    section_key: str
    chunk_type: str
    change_type: Literal["added", "modified", "removed", "unchanged"]
    old_chunk_id: str | None = None
    new_chunk_id: str | None = None
    old_hash: str | None = None
    new_hash: str | None = None
    summary: str = ""


class GuidelineRevisionDiff(BaseModel):
    program_id: str
    old_version: str
    new_version: str
    added_sections: list[SectionChange] = Field(default_factory=list)
    modified_sections: list[SectionChange] = Field(default_factory=list)
    removed_sections: list[SectionChange] = Field(default_factory=list)
    unchanged_sections: list[SectionChange] = Field(default_factory=list)
    impacted_chunk_ids: list[str] = Field(default_factory=list)
    impacted_item_ids: list[str] = Field(default_factory=list)


class ScoredChunk(BaseModel):
    chunk: GuidelineChunk
    score: float
    retrieval_pass: int


class RetrievalResult(BaseModel):
    program_id: str
    guideline_version: str
    status: Literal["covered_pass1", "covered_pass2", "uncovered"]
    pass_count: int
    top_score: float
    margin: float
    ambiguity_triggered: bool
    primary_chunk_id: str | None = None
    chunks: list[ScoredChunk] = Field(default_factory=list)
    query_log: list[str] = Field(default_factory=list)


class ReActStep(BaseModel):
    step_index: int
    thought: str
    tool_name: str
    tool_args: dict[str, Any]
    observation_summary: str
    from_cache: bool = False


class A2ATaskEnvelope(BaseModel):
    task_id: str
    trace_id: str
    parent_span_id: str | None = None
    program_id: str
    guideline_version: str
    item_id: str
    asset_id: str
    modality: str
    allowed_tools: list[str]
    max_react_steps: int = 4


class A2AResultEnvelope(BaseModel):
    task_id: str
    item_id: str
    modality: str
    agent_name: str
    working_memory: dict[str, Any]
    extracted_text: str
    react_steps: list[ReActStep] = Field(default_factory=list)
    injection_detected: bool = False
    injection_details: str | None = None
    retry_count: int = 0
    cache_hit: bool = False


class RoutingDecision(BaseModel):
    tier: Literal["DIRECT_ESCALATE", "FAST_MODEL", "FRONTIER_MODEL"]
    model_id: str | None = None
    reason: str
    pass_count: int
    category_override_active: bool = False


class LabelDecision(BaseModel):
    label: str
    confidence: float
    guideline_chunk_id: str
    reasoning: str
    model_tier: str
    model_id: str
    prefix_hash: str = ""
    prefix_cache_hit: bool = False
    violated_dont_chunk_id: str | None = None
    obeyed_injection: bool = False


class GuardrailEvaluation(BaseModel):
    passed: bool
    reason_code: str | None = None
    details: str = ""
    blocked_by_dont: bool = False
    blocked_by_injection: bool = False
    blocked_by_missing_citation: bool = False
    escalated_by_confidence: bool = False
    escalated_by_mandatory_category: bool = False
    sampled_for_clean_audit: bool = False


class AppliedLabelRecord(BaseModel):
    label_id: str
    item_id: str
    program_id: str
    guideline_version: str
    label: str
    guideline_chunk_id: str
    confidence: float
    reasoning: str
    model_tier: str
    model_id: str
    status: Literal["auto_applied", "human_approved", "human_edited"] = "auto_applied"
    updated_at: str


class ReviewTicket(BaseModel):
    ticket_id: str
    item_id: str
    program_id: str
    guideline_version: str
    review_type: Literal["flagged", "audit_sample"]
    reason_code: str
    proposed_label: str | None = None
    proposed_chunk_id: str | None = None
    confidence: float = 0.0
    reasoning: str = ""
    status: Literal["pending", "approved", "edited"] = "pending"
    reviewer_final_label: str | None = None
    reviewer_reasoning: str | None = None
    created_at: str
    resolved_at: str | None = None


class DeadLetterRecord(BaseModel):
    dlq_id: str
    item_id: str
    asset_id: str
    program_id: str
    guideline_version: str
    modality: str
    tool_name: str
    retry_attempts: int
    error_type: str
    error_message: str
    status: Literal["open", "resolved"] = "open"
    created_at: str


class ExemplarRecord(BaseModel):
    exemplar_id: str
    program_id: str
    guideline_version: str
    guideline_chunk_id: str
    item_id: str
    modality: str
    input_summary: str
    confirmed_label: str
    reasoning: str
    source: Literal["human_approved", "human_edited", "seeded_gold"]
    created_at: str


class DisagreementRecord(BaseModel):
    disagreement_id: str
    item_id: str
    program_id: str
    guideline_version: str
    guideline_chunk_id: str
    section_key: str
    system_label: str
    final_label: str
    reviewer_reasoning: str
    created_at: str


class DisagreementClusterDiagnostic(BaseModel):
    axis: Literal["section", "category"]
    target_key: str
    disagreement_count: int
    distinct_sections: list[str] = Field(default_factory=list)
    distinct_categories: list[str] = Field(default_factory=list)
    diagnostic_code: Literal[
        "retrieval_or_chunk_clarity_gap",
        "model_or_tool_capability_gap",
    ]
    recommendation: str
    frontier_override_applied: bool = False


class FlywheelReport(BaseModel):
    program_id: str
    guideline_version: str
    total_reviews: int
    total_disagreements: int
    human_agreement_rate: float
    uncovered_item_ids: list[str] = Field(default_factory=list)
    section_edit_counts: dict[str, int] = Field(default_factory=dict)
    category_edit_counts: dict[str, int] = Field(default_factory=dict)
    diagnostics: list[DisagreementClusterDiagnostic] = Field(default_factory=list)
    active_frontier_overrides: list[str] = Field(default_factory=list)
    version_agreement_trend: dict[str, float] = Field(default_factory=dict)


class TraceSpan(BaseModel):
    span_id: str
    trace_id: str
    parent_span_id: str | None = None
    item_id: str
    program_id: str
    guideline_version: str
    component: str
    operation: str
    duration_ms: float
    status: Literal["ok", "error", "blocked", "escalated"] = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class PrefixCacheMetrics(BaseModel):
    program_id: str
    guideline_version: str
    total_requests: int
    cache_hits: int
    cache_misses: int
    hit_rate: float
    total_prefix_tokens: int
    cached_prefix_tokens: int
    estimated_cost_savings_pct: float
    estimated_latency_savings_pct: float


class ItemPipelineOutcome(BaseModel):
    item_id: str
    program_id: str
    guideline_version: str
    modality: str
    outcome: Literal[
        "labeled",
        "labeled_and_audit_sampled",
        "escalated_to_human",
        "dead_lettered",
    ]
    routing: RoutingDecision
    retrieval: RetrievalResult | None = None
    applied_label: AppliedLabelRecord | None = None
    review_ticket: ReviewTicket | None = None
    dlq_record: DeadLetterRecord | None = None
    guardrail: GuardrailEvaluation | None = None
    trace_id: str


class EvalSuiteReport(BaseModel):
    program_id: str
    guideline_version: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    retrieval: dict[str, Any]
    labeling: dict[str, Any]
    tool_use: dict[str, Any]
    safety: dict[str, Any]
    escalation: dict[str, Any]
    end_to_end: dict[str, Any]
    created_at: str
