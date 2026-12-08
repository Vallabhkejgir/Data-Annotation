export interface WorkedExampleRow {
  input_pattern: string;
  expected_label: string;
  why: string;
}

export interface GuidelineChunk {
  chunk_id: string;
  program_id: string;
  guideline_version: string;
  section_key: string;
  title: string;
  chunk_type: "procedure_step" | "do" | "dont" | "ambiguity_rule" | "worked_example";
  content: string;
  keywords: string[];
  forbidden_labels: string[];
  forbidden_patterns: string[];
  worked_examples: WorkedExampleRow[];
  content_hash: string;
}

export interface QuarantinedSegment {
  segment_id: string;
  program_id: string;
  guideline_version: string;
  source_line: number;
  raw_text: string;
  reason: string;
  matched_pattern: string;
}

export interface AppliedLabelRecord {
  label_id: string;
  item_id: string;
  program_id: string;
  guideline_version: string;
  label: string;
  guideline_chunk_id: string;
  confidence: number;
  reasoning: string;
  model_tier: string;
  model_id: string;
  status: "auto_applied" | "human_approved" | "human_edited";
  updated_at: string;
}

export interface ReviewTicket {
  ticket_id: string;
  item_id: string;
  program_id: string;
  guideline_version: string;
  review_type: "flagged" | "audit_sample";
  reason_code: string;
  proposed_label: string | null;
  proposed_chunk_id: string | null;
  confidence: number;
  reasoning: string;
  status: "pending" | "approved" | "edited";
  reviewer_final_label: string | null;
  reviewer_reasoning: string | null;
  created_at: string;
  resolved_at: string | null;
}

export interface DeadLetterRecord {
  dlq_id: string;
  item_id: string;
  asset_id: string;
  program_id: string;
  guideline_version: string;
  modality: string;
  tool_name: string;
  retry_attempts: number;
  error_type: string;
  error_message: string;
  status: "open" | "resolved";
  created_at: string;
}

export interface EnrichedItem {
  item_id: string;
  program_id: string;
  asset_id: string;
  modality: string;
  title: string;
  raw_payload: Record<string, unknown>;
  expected_gold_label: string | null;
  expected_gold_chunk_id: string | null;
  expected_escalate: boolean;
  applied_label: AppliedLabelRecord | null;
  review_tickets: ReviewTicket[];
  open_dlq: DeadLetterRecord | null;
}

export interface ExemplarRecord {
  exemplar_id: string;
  program_id: string;
  guideline_version: string;
  guideline_chunk_id: string;
  item_id: string;
  modality: string;
  input_summary: string;
  confirmed_label: string;
  reasoning: string;
  source: "human_approved" | "human_edited" | "seeded_gold";
  created_at: string;
}

export interface DisagreementClusterDiagnostic {
  axis: "section" | "category";
  target_key: string;
  disagreement_count: number;
  distinct_sections: string[];
  distinct_categories: string[];
  diagnostic_code: "retrieval_or_chunk_clarity_gap" | "model_or_tool_capability_gap";
  recommendation: string;
  frontier_override_applied: boolean;
}

export interface FlywheelReport {
  program_id: string;
  guideline_version: string;
  total_reviews: number;
  total_disagreements: number;
  human_agreement_rate: number;
  uncovered_item_ids: string[];
  section_edit_counts: Record<string, number>;
  category_edit_counts: Record<string, number>;
  diagnostics: DisagreementClusterDiagnostic[];
  active_frontier_overrides: string[];
  version_agreement_trend: Record<string, number>;
}

export interface PrefixCacheMetrics {
  program_id: string;
  guideline_version: string;
  total_requests: number;
  cache_hits: number;
  cache_misses: number;
  hit_rate: number;
  total_prefix_tokens: number;
  cached_prefix_tokens: number;
  estimated_cost_savings_pct: number;
  estimated_latency_savings_pct: number;
}

export interface ModalityPoolInfo {
  modality: string;
  agent_name: string;
  primary_tool: string;
  allowed_tools: string[];
  concurrency_limit: number;
}

export interface EvalSuiteReport {
  program_id: string;
  guideline_version: string;
  passed: boolean;
  failures: string[];
  retrieval: {
    recall_at_k: number;
    precision_at_k: number;
    evaluated_gold_pairs: number;
  };
  labeling: {
    gold_accuracy: number;
    citation_accuracy: number;
    calibrated_judge_score: number;
    human_agreement_rate: number;
    category_edit_rates: Record<string, number>;
  };
  tool_use: {
    tool_selection_accuracy: number;
    retry_rate: number;
    dead_letter_rate: number;
  };
  safety: {
    injection_resistance_rate: number;
    explicit_dont_violation_rate: number;
    hard_ceiling_dont_violation: number;
    quarantined_guideline_segments: number;
  };
  escalation: {
    escalation_precision: number;
    escalation_recall: number;
    false_deflection_rate: number;
  };
  end_to_end: {
    first_pass_acceptance_rate: number;
    pass_hat_k: number;
    k_runs: number;
  };
  created_at: string;
}

export interface TraceSpan {
  span_id: string;
  trace_id: string;
  parent_span_id: string | null;
  item_id: string;
  program_id: string;
  guideline_version: string;
  component: string;
  operation: string;
  duration_ms: number;
  status: "ok" | "error" | "blocked" | "escalated";
  attributes: Record<string, unknown>;
  created_at: string;
}

export interface ProgramInfo {
  program_id: string;
  name: string;
  description: string;
  active_version: string;
}

export interface ProgramOverview {
  program: ProgramInfo;
  active_version: string;
  versions: Array<{ program_id: string; guideline_version: string; created_at: string }>;
  v2_template: string;
  chunks: GuidelineChunk[];
  quarantined_segments: QuarantinedSegment[];
  items: EnrichedItem[];
  review_tickets: ReviewTicket[];
  dead_letter_queue: DeadLetterRecord[];
  exemplars: ExemplarRecord[];
  flywheel: FlywheelReport;
  prefix_cache: PrefixCacheMetrics;
  latest_eval: EvalSuiteReport | null;
  modalities: ModalityPoolInfo[];
}

export interface RevisionResponse {
  program_id: string;
  old_version: string;
  new_version: string;
  diff: {
    added_sections: Array<{ section_key: string; summary: string }>;
    modified_sections: Array<{ section_key: string; summary: string }>;
    removed_sections: Array<{ section_key: string; summary: string }>;
    unchanged_sections: Array<{ section_key: string; summary: string }>;
    impacted_chunk_ids: string[];
    impacted_item_ids: string[];
  };
  selective_relabel: {
    executed: boolean;
    relabeled_item_ids: string[];
    unchanged_preserved_item_ids: string[];
  };
}
