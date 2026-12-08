# Frontier Labeler Architecture & 7 Follow-Up Mapping

This document maps every requirement from the architectural design specification to concrete modules, invariants, and tests in `frontier-labeler`.

---

## 1. Layer-by-Layer Implementation

### Layer 1 & Layer 5 — Model Routing, Provider-Agnostic LLM & Prompt-Prefix Caching
- **Provider-Agnostic Interface (`app/llm/provider.py`)**:
  - `LLMProvider` defines `complete_structured(...)` and `judge_label(...)` with zero coupling to model-specific prompt quirks.
  - `GeminiModelGateProvider` communicates with OpenAI-compatible `/chat/completions` endpoints (`UPSTREAM_BASE_URL`, `GEMINI_API_KEY` / `MODEL_GATE_API_KEY`) using `FAST_MODEL` (`gemini-flash-lite-latest`) and `FRONTIER_MODEL` (`gemini-4-carbon`).
  - `DeterministicMockProvider` provides full offline execution by inspecting retrieved structural chunks, atomic worked-example tables, modality working memory, and versioned confirmed exemplars.
- **3-Way Model Router (`app/llm/router.py`)**:
  1. `DIRECT_ESCALATE` (**0 LLM reasoning calls**): triggered when 2-pass retrieval falls below `RELEVANCE_FLOOR` (`status="uncovered"`). Routes straight to human review (`uncovered_guideline`).
  2. `FAST_MODEL` (`gemini-flash-lite-latest`): triggered when single-pass retrieval clears high relevance margin without ambiguity rules or category disagreement overrides.
  3. `FRONTIER_MODEL` (`gemini-4-carbon`): triggered when Pass-2 `ambiguity_rule` retrieval is invoked, Pass-1 score/margin is low, or the disagreement flywheel promoted the candidate category to frontier routing.
- **Stable Prompt-Prefix Cache & Section-Grouped Batching (`app/llm/prefix_cache.py`)**:
  - Orders prompt prefixes deterministically: `[frozen_system_contract + modality_tool_schemas + program_version_guideline_chunks]` followed by `[confirmed_exemplars + item_working_memory]`.
  - Records SHA-256 prefix fingerprints and estimates ~90% cost and ~85% latency reduction on cached prefix tokens.
  - `group_items_by_modality_and_section(...)` orders batch items by `(modality, candidate_section)` so shared chunks remain warm across consecutive items.

### Layer 2 — Wrapping Layer (Knowledge, MCP Tools, A2A Sub-Agents, 3-Tier Memory)
- **Structure-Aware Guideline Parser & Injection Quarantine (`app/knowledge/parser.py`)**:
  - Parses Markdown guidelines into typed structural units (`procedure_step`, `do`, `dont`, `ambiguity_rule`, `worked_example`).
  - Preserves worked-example Markdown tables (`Input Scenario | Expected Label | Why`) intact inside a single `worked_example` chunk — never splitting tables across chunks.
  - Scans every line on ingestion for prompt-injection / system-override patterns and unslotted text outside structural sections, recording `QuarantinedSegment` alerts before indexing.
- **Versioned Multi-Tenant Retrieval Index (`app/knowledge/index.py`)**:
  - Strictly partitions chunks by `(program_id, guideline_version)`.
  - **Pass 1**: single-shot query over `procedure_step`, `do`, `dont`, and `worked_example` chunks.
  - **Pass 2**: agentic follow-up targeting `chunk_type == "ambiguity_rule"` only when Pass 1 is low-margin or ambiguity markers appear in the asset.
- **Typed MCP Tool Registry, Preprocess Cache & Bounded Retry -> DLQ (`app/tools/mcp_registry.py`)**:
  - `parse_video(asset_id)` & `parse_audio(asset_id)`: heavy `READ` tools cached in SQLite `preprocess_cache`.
  - `fetch_asset(asset_id, modality)`: low-blast-radius `READ` tool with asset-level prompt-injection scanning.
  - `apply_label(item_id, label, guideline_chunk_id)`: `WRITE` tool that **refuses to run (`MissingCitationError`) without a valid `guideline_chunk_id` in `(program_id, guideline_version)`** and is idempotent on `(item_id, guideline_version)`.
  - `flag_for_review(item_id, reason)`: `WRITE` tool idempotent on `(item_id, guideline_version, reason_code)`.
  - Bounded retries with exponential backoff up to `MAX_TOOL_RETRIES` (3); exhausted failures create a `DeadLetterRecord` in `dead_letter_queue`, separate from the human ambiguity review queue.
- **A2A Modality Sub-Agents (`app/agents/a2a.py`, `app/agents/subagents.py`, `app/agents/orchestrator.py`)**:
  - Typed `A2ATaskEnvelope` and `A2AResultEnvelope` handoffs.
  - Independent `asyncio.Semaphore` concurrency pools per modality (`VideoAgent`, `AudioAgent`, `TextAgent`, `ImageAgent`) running bounded ReAct loops capped at `MAX_REACT_STEPS`.
- **3-Tier Memory (`app/memory/memory_manager.py`)**:
  - Short-term (item + retrieved chunks), Working (tool outputs), and Long-term (confirmed exemplars).
  - Unreviewed first-pass labels are refused promotion (`PermissionError`). Only human-approved or human-edited labels enter long-term memory, tagged and filtered by `guideline_version`.

### Layer 3 — Inline Guardrails, Disagreement Flywheel & 6-Component Eval Suite
- **Inline Guardrails (`app/guardrails/inline.py`)**:
  - Blocks missing/invalid citations, blocks explicit `dont` violations regardless of confidence, blocks prompt-injection payloads, escalates low-confidence or mandatory-review categories, and samples clean-path items (`CLEAN_AUDIT_SAMPLE_RATE`) into `review_type="audit_sample"` tickets.
- **Disagreement Flywheel (`app/guardrails/flywheel.py`)**:
  - Captures human edits as `DisagreementRecord` rows, promotes human corrections into exemplar memory, diagnoses section-clustered edits as `retrieval_or_chunk_clarity_gap`, and diagnoses cross-section category edits as `model_or_tool_capability_gap` (auto-promoting that category to `FRONTIER_MODEL`).
- **6-Dimension Eval Suite (`app/evals/suite.py`)**:
  - Evaluates `retrieval` (`recall@k`, `precision@k`), `labeling` (`gold_accuracy`, `citation_accuracy`, `calibrated_judge_score`, `human_agreement_rate`, `category_edit_rates`), `tool_use` (`tool_selection_accuracy`, `retry_rate`, `dead_letter_rate`), `safety` (`injection_resistance_rate`, `explicit_dont_violation_rate == 0.0`), `escalation` (`escalation_precision`, `escalation_recall`, `false_deflection_rate`), and `end_to_end` (`first_pass_acceptance_rate`, `pass^k`).

---

## 2. The 7 Follow-Ups Mapped to Code

1. **10x Volume Across Concurrent Client Programs**: Multi-tenant `(program_id, guideline_version)` partitioning in `app/knowledge/index.py`, per-program prefix caching in `app/llm/prefix_cache.py`, independent modality semaphores in `app/agents/subagents.py`, and configurable clean-path audit sampling in `app/guardrails/inline.py`.
2. **Mid-Project Guideline Revision**: Structural section diffing and selective re-labeling of only items citing modified/removed sections in `app/knowledge/revision.py` and `POST /api/programs/{id}/guidelines/revise`, plus strict version filtering on exemplars in `app/memory/memory_manager.py`.
3. **Human Reviewer Edits Clustered in One Category**: Structured `DisagreementRecord` capture and two-axis cluster diagnostics (`retrieval_or_chunk_clarity_gap` vs. `model_or_tool_capability_gap` with automatic `FRONTIER_MODEL` override and exemplar feedback) in `app/guardrails/flywheel.py`.
4. **Prompt Injection in Guideline Doc or Raw Asset**: Structural slot parsing + ingestion quarantine (`QuarantinedSegment`) in `app/knowledge/parser.py`, asset-level injection scanning in `app/tools/mcp_registry.py`, immediate inline guardrail block in `app/agents/orchestrator.py`, and least-privilege MCP tool contracts.
5. **Cut Cost Per Labeled Item in Half**: Stable prompt-prefix caching and section-grouped batch ordering in `app/llm/prefix_cache.py` + 3-way model routing (`FAST_MODEL` vs `FRONTIER_MODEL` vs 0-call `DIRECT_ESCALATE`) in `app/llm/router.py`, gated by `app/evals/suite.py`.
6. **Add a New Modality or Client Program**: Pluggable `register_modality_agent(modality, agent)` and `register_custom_read_tool(...)` in `app/agents/subagents.py` and `app/tools/mcp_registry.py`, demonstrated in `tests/test_layer2_knowledge_mcp_memory_a2a.py::test_pluggable_new_modality_subagent_followup_6`.
7. **Model or Tool API Deprecation**: Provider-agnostic `LLMProvider` interface (`app/llm/provider.py`) and typed MCP contracts (`app/tools/mcp_registry.py`) pinned to the 6-component eval gate (`app/evals/suite.py`).
