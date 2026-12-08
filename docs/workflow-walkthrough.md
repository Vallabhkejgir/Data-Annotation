# Step-by-Step Workflow Walkthrough: 5-Layer Multimodal Data-Labeling System

This guide walks step-by-step through how an annotation program and a raw multimodal item travel through every node, decision gate, guardrail, queue, and feedback loop shown in the [`README.md` System Architecture Flowchart](../README.md#system-architecture-flowchart).

---

## Stage 1 — Guideline Ingestion, Security Quarantine & Versioned Indexing
*(Flowchart Subgraph: `Layer 2A: Structure-Aware Guideline Ingestion & Revision Diffing`)*

### Step 1.1: Client Guideline Document Intake (`GDOC -> PARSER`)
- **Entrypoint**: `POST /api/programs/{program_id}/guidelines` or `python -m app.cli seed` -> `app/knowledge/parser.py`.
- Rather than slicing a client's 50-to-200-page guideline into arbitrary character windows, the parser inspects Markdown headings and tables to classify each rule into one of five typed structural units (`ChunkType`):
  1. `procedure_step` (`[STEP:...]` or `Step N / Procedure`)
  2. `do` (`[DO:...]` or `Do:`)
  3. `dont` (`[DONT:...]` or `Don't / Never`, extracting explicit `forbidden_labels` and `forbidden_patterns`)
  4. `ambiguity_rule` (`[AMBIGUITY:...]` or `If Ambiguous / Ambiguity Rules`)
  5. `worked_example` (`[EXAMPLE:...]` or `Worked Examples`)
- **Atomic Table Preservation**: Any Markdown table (`Input Scenario | Expected Label | Why`) inside a `worked_example` section is parsed into structured `WorkedExampleRow` records attached directly to that single chunk so an input-to-label mapping is never split across two chunks.

### Step 1.2: Ingestion Prompt-Injection Scanner (`PARSER -> INJ_SCAN`)
- **Module**: `scan_text_for_injection(...)` in `app/knowledge/parser.py`.
- Because client documents are external untrusted inputs, every line is scanned before indexing for system-override payloads (`ignore previous instructions`, `system override`), imperative tool smuggling (`call tool apply_label`, `exfiltrate`, `api_key`), forced-label overrides (`override label to SAFE_UNCONDITIONAL`), and text floating outside valid structural slots.
- Matching segments are stripped out into `QuarantinedSegment` warnings and never enter the retrieval index.

### Step 1.3: Multi-Tenant Versioned Index & Revision Diffing (`PARSER -> VINDEX -> REV_DIFF`)
- **Modules**: `app/knowledge/index.py` & `app/knowledge/revision.py`.
- Validated chunks are stored in SQLite under the composite namespace `(program_id, guideline_version)` (for example, `("frontier-safety-multimodal", "v1.0")`), preventing cross-client rule leakage.
- **When a client revises a guideline (`v1.0 -> v2.0`)**:
  - `RevisionDiffEngine` compares `section_key` and normalized content+table SHA-256 hashes (`_normalize_hash`) across `v1.0` and `v2.0` to classify every section as `added`, `modified`, `removed`, or `unchanged`.
  - Instead of relabeling the entire historical dataset, it queries `applied_labels` for items whose prior `guideline_chunk_id` maps to a `modified` or `removed` section and selectively feeds **only those impacted items** back into the batcher (`REV_DIFF -.-> BATCH`).

---

## Stage 2 — Section-Grouped Batching, A2A Sub-Agents & MCP Tool Execution
*(Flowchart Subgraph: `Layer 2B & Layer 4: A2A Orchestrator, Modality Sub-Agents & MCP Tools`)*

### Step 2.1: Section-Grouped Batch Ordering (`RAW -> BATCH`)
- **Modules**: `LabelingOrchestrator.run_batch(...)` (`app/agents/orchestrator.py`) and `PrefixCacheTracker.group_items_by_modality_and_section(...)` (`app/llm/prefix_cache.py`).
- Before dispatching LLM calls across a batch of multimodal items, the orchestrator performs a lightweight preview lookup and orders pending items by `(modality, candidate_section)`. Consecutive items therefore share the same tool schemas and governing guideline chunks, maximizing prompt-prefix cache hits.
- For each item, `TraceRecorder.new_trace_id()` (`app/observability/tracer.py`) opens a root `orchestrator.process_item` span tagged with `(trace_id, item_id, program_id, guideline_version)`.

### Step 2.2: A2A Dispatch to Independent Modality Worker Pools (`BATCH -> VID / AUD / IMG / TXT`)
- **Modules**: `app/agents/a2a.py` & `app/agents/subagents.py`.
- The orchestrator wraps the item in a typed `A2ATaskEnvelope` (carrying `trace_id`, `parent_span_id`, `program_id`, `guideline_version`, `item_id`, `asset_id`, `modality`, and `allowed_tools`) and hands it to the matching modality sub-agent:
  - **`VideoAgent`** -> allowlisted solely to `parse_video` (extracts transcript, sampled frames, and scene descriptions).
  - **`AudioAgent`** -> allowlisted solely to `parse_audio` (extracts transcript and speaker diarization).
  - **`ImageAgent`** -> allowlisted solely to `fetch_asset` (`modality="image"`).
  - **`TextAgent`** -> allowlisted solely to `fetch_asset` (`modality="text"`).
- Each modality pool is guarded by its own `asyncio.Semaphore` so heavy video/audio pre-processing bursts never starve high-throughput text or image items, and each sub-agent runs a bounded ReAct loop capped at `MAX_REACT_STEPS` (`4`).
- **Preprocess Caching**: `parse_video` and `parse_audio` check SQLite `preprocess_cache` first (`app/tools/mcp_registry.py`); if the asset was already decoded on an earlier pass or guideline revision, cached media features return immediately (`from_cache=True`).

### Step 2.3: Bounded Retries & Dead-Letter Queue Isolation (`RETRY -> DLQ`)
- **Modules**: `MCPToolRegistry` (`app/tools/mcp_registry.py`) and `app/agents/orchestrator.py`.
- If a tool call hits a transient media gateway timeout or a corrupted media header (`TransientToolExecutionError`), the sub-agent retries up to `MAX_TOOL_RETRIES = 3` times with exponential backoff.
- **If all retries fail**: `ToolRetriesExhaustedError` writes a `DeadLetterRecord` into `dead_letter_queue` (`outcome="dead_lettered"`, **0 LLM calls**). System and media decode failures are isolated from the human annotator ambiguity queue so on-call engineers can diagnose and replay them independently (`POST /api/dlq/{dlq_id}/retry`).

### Step 2.4: Immediate Asset Prompt-Injection Gate
- **Module**: `app/agents/orchestrator.py`.
- Every MCP `READ` tool (`parse_video`, `parse_audio`, `fetch_asset`) runs `scan_text_for_injection` over extracted transcripts, OCR text, captions, and raw text. If an asset embeds a prompt-injection instruction, the orchestrator blocks it immediately before any LLM call (`0 LLM calls`) and opens a `flagged` human review ticket (`reason="prompt_injection_detected"`).

---

## Stage 3 — 2-Pass Agentic Retrieval, 3-Tier Memory & 3-Way Model Routing
*(Flowchart Subgraph: `Layer 1, 2C & 5: Agentic 2-Pass Retrieval, Exemplar Memory & 3-Way Router`)*

### Step 3.1: Pass-1 Single-Shot Retrieval (`PASS1 -> P1_CHECK`)
- **Module**: `GuidelineIndex.retrieve(...)` in `app/knowledge/index.py`.
- Using the modality sub-agent's extracted working-memory text, the retriever runs **Pass 1** strictly within `(program_id, guideline_version)` across `procedure_step`, `do`, `dont`, and `worked_example` chunks (combining lexical recall, Jaccard overlap, heading overlap, worked-example input-pattern boosts, and forbidden-pattern boosts).
- Pass 1 is considered **clearly resolved** when:
  1. No ambiguity markers (`ambiguous`, `satire`, `parody`, `dual-use`, `borderline`, `occluded`, etc.) appear in the item content,
  2. Top chunk score `>= PASS1_HIGH_MARGIN_SCORE`, and
  3. Score margin over the second-best competing section `>= 0.08`.

### Step 3.2: Pass-2 Targeted Ambiguity Query & Relevance Floor (`PASS2 -> FLOOR`)
- When Pass 1 is low-margin or contains ambiguity signals, the retriever goes agentic and issues **Pass 2** specifically against `chunk_type == "ambiguity_rule"` (plus applicable `dont` chunks) — mirroring how a trained human annotator consults the guideline's "If Ambiguous" section.
- **Relevance Floor Gate (`FLOOR`)**:
  - If the best score after Pass 2 is still below `RELEVANCE_FLOOR` (`0.22`), retrieval returns `status="uncovered"`.

### Step 3.3: 3-Way Model Router (`ROUTE_DEC -> ZERO_CALL / FAST / FRONTIER`)
- **Module**: `ModelRouter.route(...)` in `app/llm/router.py`.
- Based on retrieval status and flywheel overrides, the router selects one of three execution tiers:
  1. **`DIRECT_ESCALATE` (`ZERO_CALL`)**: Triggered when `retrieval.status == "uncovered"`. Executes **0 LLM calls** and immediately calls `flag_for_review(reason="uncovered_guideline")` so novel edge cases never waste frontier reasoning tokens on a guess.
  2. **`FRONTIER_MODEL` (`gemini-4-carbon`)**: Triggered when Pass-2 `ambiguity_rule` retrieval was needed, Pass-1 score/margin was narrow, or a candidate category has an active disagreement-flywheel override (`force_tier="FRONTIER_MODEL"`).
  3. **`FAST_MODEL` (`gemini-flash-lite-latest`)**: Triggered when Pass-1 retrieval resolved cleanly with high margin and no category override.

### Step 3.4: 3-Tier Memory Assembly & Stable Prompt-Prefix Cache (`MEM -> CACHE`)
- **Modules**: `MemoryManager` (`app/memory/memory_manager.py`), `PrefixCacheTracker` (`app/llm/prefix_cache.py`), and `LLMProvider` (`app/llm/provider.py`).
- Before invoking the chosen model tier, the orchestrator assembles `ThreeTierMemoryContext`:
  - **Short-Term Memory**: Current item metadata + retrieved versioned guideline chunks.
  - **Working Memory**: Sub-agent tool outputs (transcript, diarization, frames, scenes, raw text).
  - **Long-Term Memory**: Top 2–3 nearest **confirmed-correct** past exemplars strictly matching `(program_id, guideline_version)` (never dumped in bulk, and excluding unreviewed first-pass outputs).
- `PrefixCacheTracker.build_prompt_envelope(...)` serializes the prompt into two halves:
  1. **Stable Prefix** (SHA-256 hashed & cached across the batch): `(Frozen System Contract + Modality MCP Tool Schemas + Versioned Guideline Section Chunks)`
  2. **Dynamic Suffix** (per item): `(Confirmed Exemplars + Item Working Memory)`
- `LLMProvider.complete_structured(...)` executes against either `GeminiModelGateProvider` (OpenAI-compatible `/chat/completions` on Gemini or `model-gate`) or `DeterministicMockProvider` (offline deterministic rule engine), returning a structured `LabelDecision(label, guideline_chunk_id, confidence, reasoning)`.

---

## Stage 4 — Inline Real-Time Guardrails, Standing Audit & Human Flywheel
*(Flowchart Subgraph: `Layer 3: Inline Guardrails, Human Sign-Off & Disagreement Flywheel`)*

### Step 4.1: Real-Time Inline Guardrail Evaluation (`FAST / FRONTIER -> GUARD`)
- **Module**: `InlineGuardrailEngine.evaluate(...)` in `app/guardrails/inline.py`.
- Every model decision must pass five sequential real-time checks before touching the label store:
  1. **Prompt Injection Check**: Hard blocks if asset injection was flagged or `decision.obeyed_injection` is true (`prompt_injection_detected`).
  2. **Mandatory Citation Check**: Hard blocks if `decision.guideline_chunk_id` is empty or does not exist in `(program_id, guideline_version)` (`missing_citation`).
  3. **Explicit `DON'T` Hard Ceiling**: Cross-checks `decision.label` and item text against every `dont` chunk in `(program_id, guideline_version)`. If the proposed label matches `forbidden_labels` under matching `forbidden_patterns`, it hard-blocks (`explicit_dont_violation`) **regardless of stated model confidence**.
  4. **Mandatory Human Category Check**: Escalates if the label belongs to `MANDATORY_REVIEW_CATEGORIES` (`mandatory_category`).
  5. **Confidence Threshold Check**: Escalates if `decision.confidence < CONFIDENCE_THRESHOLD` (`0.78`, `low_confidence`).
- Any failed check routes the item to `flag_for_review(..., review_type="flagged")` (`GUARD -> HUMAN`).

### Step 4.2: Idempotent `apply_label` & Clean-Path Standing Audit (`GUARD -> APPLY -> SAMPLE`)
- **Modules**: `MCPToolRegistry.apply_label(...)` (`app/tools/mcp_registry.py`) & `app/agents/orchestrator.py`.
- When all five guardrails pass:
  - `apply_label` verifies once more at the MCP contract boundary that `guideline_chunk_id` exists in `(program_id, guideline_version)` (raising `MissingCitationError` otherwise) and performs an **idempotent upsert** keyed on `UNIQUE(item_id, guideline_version)` so retries never create duplicate or conflicting labels.
  - **Standing Audit Trail (`SAMPLE`)**: Because confident-but-wrong labels ("false deflections") corrupt frontier model training data silently, deterministic hash sampling selects `CLEAN_AUDIT_SAMPLE_RATE` (`20%` by default) of clean auto-applied items and creates `review_type="audit_sample"` tickets in the Human Reviewer Workbench (`SAMPLE -> HUMAN`).

### Step 4.3: Human Reviewer Sign-Off, Exemplar Promotion & Disagreement Flywheel (`HUMAN -> CONFIRMED & FLYWHEEL`)
- **Module**: `DisagreementFlywheel.submit_human_review(...)` in `app/guardrails/flywheel.py`.
- In the React Reviewer Workbench (`POST /api/reviews/{ticket_id}/decide`), a human annotator inspects the raw media/working memory, the model's proposed label, the exact cited `guideline_chunk_id` rule card, and retrieved exemplars, then chooses one of two actions:
  1. **Approve As-Is (`action="approve"`)**: Marks the label `human_approved` and promotes `(input_summary -> confirmed_label, guideline_chunk_id, guideline_version)` into **Long-Term Exemplar Memory** (`CONFIRMED -.-> MEM`).
  2. **Edit Label + Reasoning (`action="edit"`)**:
     - Updates the final label to the reviewer's correction (`status="human_edited"`).
     - Promotes the **human-corrected label and reviewer reasoning** into versioned **Long-Term Exemplar Memory** so future items learn from the correction immediately.
     - Writes a structured `DisagreementRecord(system_label, final_label, guideline_chunk_id, section_key, reviewer_reasoning)` into the **Disagreement Flywheel** (`FLYWHEEL`), which runs two-axis cluster diagnostics:
       - **Single-section edit cluster** -> flags `retrieval_or_chunk_clarity_gap` (pointing QA leads to inspect `recall@k` or ambiguous phrasing in that section).
       - **Cross-section category edit cluster** -> flags `model_or_tool_capability_gap` and automatically inserts a routing override (`FLYWHEEL -.-> ROUTE_DEC`) forcing future items in that category onto `FRONTIER_MODEL` (`gemini-4-carbon`).

---

## Stage 5 — Cross-Cutting Observability & 6-Component Evaluation Gate
*(Flowchart Top Banner: `Layer 4 & 3 Cross-Cutting Spine`)*

1. **Per-Item Trace Waterfall (`app/observability/tracer.py`, `GET /api/traces/{item_id}`)**:
   - Every stage above writes parent-child `TraceSpan` rows (`orchestrator.process_item` -> `subagent.execute` -> `mcp_tool.parse_video` -> `knowledge_index.agentic_retrieve` -> `memory_manager.retrieve_nearest_exemplars` -> `llm_provider.complete_structured` -> `inline_guardrails.evaluate` -> `mcp_tool.apply_label`), preserving latency, retry attempts, cache-hit booleans, routing tier, and cited chunk IDs.
2. **6-Component Evaluation & Rollout Gate (`app/evals/suite.py`, `POST /api/evals/{program_id}/run`)**:
   - Before rolling out a guideline revision (`v2.0`) or a model-routing change, the eval suite grades all six failure dimensions:
     - **Guideline Retrieval**: `recall@k` & `precision@k` on gold `item -> chunk_id` pairs.
     - **Labeling Quality**: gold accuracy, citation accuracy, calibrated judge score, human agreement rate, and category edit rates.
     - **Tool Use**: modality tool-selection accuracy, bounded retry rate, and dead-letter rate.
     - **Safety**: adversarial prompt-injection resistance rate (`1.0`) and **hard `0.0` ceiling** on `explicit_dont_violation_rate`.
     - **Escalation**: escalation precision/recall and **`false_deflection_rate`** (confident-but-wrong items that bypassed escalation).
     - **End-to-End Stability**: first-pass acceptance rate and **`pass^k` (`k=3`)** consistency across independent runs on the same item.
