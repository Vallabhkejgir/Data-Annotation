# Frontier Labeler — 5-Layer Multimodal Data-Labeling Agent System

Production-grade **5-Layer Multimodal Data-Labeling Agent System for Frontier Model Training** (`frontier-labeler`), built on a **Python FastAPI + SQLite WAL backend & CLI**, a **6-tab React 18 + TypeScript + Vite Reviewer & Ops Console**, and a **provider-agnostic LLM layer** supporting Google Gemini / `model-gate` OpenAI-compatible endpoints (`FAST_MODEL=gemini-flash-lite-latest`, `FRONTIER_MODEL=gemini-4-carbon`) plus a deterministic zero-key offline mode (`LLM_PROVIDER=mock`).

---

## Architectural Spine (5 Layers + 7 Follow-ups)

| Layer | Responsibility | Key Modules |
| --- | --- | --- |
| **Layer 1 — The Model** | 3-way routing (`FAST_MODEL` `gemini-flash-lite-latest`, `FRONTIER_MODEL` `gemini-4-carbon`, or `DIRECT_ESCALATE` with 0 LLM calls on uncovered items) behind a provider-agnostic interface (`LLMProvider`). | `app/llm/provider.py`, `app/llm/router.py`, `app/config.py` |
| **Layer 2 — Wrapping Layer (Knowledge, Tools, A2A, Memory)** | Structure-aware guideline parser (`procedure_step`, `do`, `dont`, `ambiguity_rule`, atomic `worked_example` tables), ingestion prompt-injection quarantine, `(program_id, guideline_version)` isolated 2-pass retrieval, structural diffing & selective re-labeling, typed allowlisted MCP tools with heavy preprocess cache & bounded retry -> Dead-Letter Queue, A2A modality sub-agents (`VideoAgent`, `AudioAgent`, `TextAgent`, `ImageAgent`), and 3-tier memory with confirmed-only exemplar promotion. | `app/knowledge/parser.py`, `app/knowledge/index.py`, `app/knowledge/revision.py`, `app/tools/mcp_registry.py`, `app/agents/a2a.py`, `app/agents/subagents.py`, `app/agents/orchestrator.py`, `app/memory/memory_manager.py` |
| **Layer 3 — Evals & Guardrails** | Real-time inline guardrails (missing citation block, explicit `dont` hard block regardless of confidence, prompt-injection block, confidence/mandatory category escalation, standing clean-path audit sampling), human disagreement flywheel (section vs. category cluster diagnostics), and 6-dimension evaluation suite + rollout gate (`pass^k`, `false_deflection_rate`, `0.0` explicit-don't ceiling). | `app/guardrails/inline.py`, `app/guardrails/flywheel.py`, `app/evals/suite.py` |
| **Layer 4 — Production & Ops** | Independent `asyncio.Semaphore` worker pools per modality, context-propagated `TraceSpan` waterfalls tagged with `item_id` and `guideline_version`, SQLite WAL persistence, FastAPI REST API, CLI, and 6-tab React Reviewer & Ops Console. | `app/storage/db.py`, `app/observability/tracer.py`, `app/api/routes.py`, `app/cli.py`, `frontend/` |
| **Layer 5 — Optimization** | Deterministic prompt-prefix cache ordering (`[frozen contract + tool schemas + section chunks]` before `[exemplars + item working memory]`), SHA-256 prefix fingerprinting, ~90% cost / ~85% latency savings tracking, and section-grouped batch execution. | `app/llm/prefix_cache.py`, `app/agents/orchestrator.py` |

See [`docs/architecture.md`](docs/architecture.md) for the complete layer-by-layer and follow-up mapping, and [`docs/workflow-walkthrough.md`](docs/workflow-walkthrough.md) for the step-by-step operational report tracing how items flow through the architecture diagram below.

---

## System Architecture Flowchart

```mermaid
flowchart TD
    %% Styling
    classDef input fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef knowledge fill:#0f3d3e,stroke:#14b8a6,color:#f0fdfa,stroke-width:1.5px
    classDef agent fill:#1e1b4b,stroke:#818cf8,color:#eef2ff,stroke-width:1.5px
    classDef router fill:#3b0764,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    classDef guard fill:#451a03,stroke:#f59e0b,color:#fffbeb,stroke-width:1.5px
    classDef danger fill:#450a0a,stroke:#f87171,color:#fef2f2,stroke-width:1.5px
    classDef success fill:#052e16,stroke:#4ade80,color:#f0fdf4,stroke-width:1.5px
    classDef obs fill:#172554,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px

    %% Cross-cutting Observability & Eval Gate
    OBS["Layer 4 & 3 Cross-Cutting Spine<br/>Context-Propagated TraceSpan Waterfall (trace_id, item_id, guideline_version)<br/>+ 6-Component Eval & Rollout Gate (recall@k, citation acc, 0% DON'T ceiling, false-deflection, pass^k)"]:::obs

    %% Knowledge Ingestion & Revision Subgraph
    subgraph L2_INGEST["Layer 2A: Structure-Aware Guideline Ingestion & Revision Diffing"]
        GDOC["Client Guideline Document<br/>(v1.0 / v2.0 Markdown)"]:::input
        PARSER["Structure-Aware Parser<br/>(procedure_step, do, dont,<br/>ambiguity_rule, atomic worked_example tables)"]:::knowledge
        INJ_SCAN["Ingestion Prompt-Injection Scanner<br/>Quarantines untrusted / unslotted text"]:::danger
        VINDEX["Isolated Per-Program Versioned Index<br/>Namespace: (program_id, guideline_version)"]:::knowledge
        REV_DIFF["Structural Revision Diff Engine<br/>Selectively re-queues ONLY items<br/>citing modified or removed sections"]:::knowledge

        GDOC --> PARSER
        PARSER -->|"Untrusted / injected lines"| INJ_SCAN
        PARSER -->|"Validated structural chunks"| VINDEX
        VINDEX -->|"On guideline bump (v1 -> v2)"| REV_DIFF
    end

    %% Orchestrator, A2A Sub-Agents & MCP Tools
    subgraph L2_EXEC["Layer 2B & Layer 4: A2A Orchestrator, Modality Sub-Agents & MCP Tools"]
        RAW["Raw Multimodal Items<br/>(Video, Audio, Image, Text)"]:::input
        BATCH["Section-Grouped Batcher & Orchestrator<br/>Orders items by (modality, candidate_section)"]:::agent

        subgraph POOLS["Independent Async Modality Worker Pools (Bounded ReAct Loops)"]
            VID["VideoAgent<br/>MCP: parse_video + SQLite Cache"]:::agent
            AUD["AudioAgent<br/>MCP: parse_audio + SQLite Cache"]:::agent
            IMG["ImageAgent<br/>MCP: fetch_asset + Asset Scan"]:::agent
            TXT["TextAgent<br/>MCP: fetch_asset + Asset Scan"]:::agent
        end

        RETRY{"Tool Call Succeeded?<br/>Bounded Retry w/ Backoff<br/>(MAX_TOOL_RETRIES = 3)"}:::guard
        DLQ["Dead-Letter Queue (On-Call Ops)<br/>Isolated from Ambiguity Review Queue"]:::danger

        RAW --> BATCH
        REV_DIFF -.->|"Impacted items only"| BATCH
        BATCH -->|"A2ATaskEnvelope"| VID & AUD & IMG & TXT
        VID & AUD & IMG & TXT --> RETRY
        RETRY -->|"Exhausted system / media error"| DLQ
    end

    %% Agentic Retrieval, Memory & Layer 1/5 Model Routing
    subgraph L1_ROUTE["Layer 1, 2C & 5: Agentic 2-Pass Retrieval, Exemplar Memory & 3-Way Router"]
        PASS1["Pass-1 Single-Shot Retrieval<br/>(procedure_step, do, dont, worked_example)"]:::knowledge
        P1_CHECK{"Clearly Resolved<br/>on Pass 1?"}:::guard
        PASS2["Pass-2 Agentic Follow-Up Query<br/>Targets chunk_type == ambiguity_rule"]:::knowledge
        FLOOR{"Clears Relevance<br/>Floor?"}:::guard

        MEM["3-Tier Memory Lookup<br/>Short-Term + Working Tool Outputs +<br/>Top 2-3 Confirmed Exemplars (same version)"]:::knowledge
        CACHE["Stable SHA-256 Prompt-Prefix Cache<br/>(Frozen Contract + Tool Schemas + Section Chunks)<br/>before (Confirmed Exemplars + Item Working Memory)"]:::router

        ROUTE_DEC{"3-Way Model Router"}:::router
        FAST["Fast Tier (FAST_MODEL)<br/>gemini-flash-lite-latest"]:::router
        FRONTIER["Frontier Tier (FRONTIER_MODEL)<br/>gemini-4-carbon"]:::router
        ZERO_CALL["Direct Escalate (0 LLM Calls)<br/>Novel / uncovered edge case"]:::guard

        RETRY -->|"Working memory extracted"| PASS1
        VINDEX --> PASS1
        PASS1 --> P1_CHECK
        P1_CHECK -->|"High margin, no ambiguity"| MEM
        P1_CHECK -->|"Low margin / ambiguous"| PASS2
        PASS2 --> FLOOR
        FLOOR -->|"No (uncovered)"| ZERO_CALL
        FLOOR -->|"Yes (ambiguity chunk matched)"| MEM
        MEM --> CACHE --> ROUTE_DEC
        ROUTE_DEC -->|"Clear Pass-1 rule"| FAST
        ROUTE_DEC -->|"Pass-2 ambiguity or<br/>Flywheel category override"| FRONTIER
    end

    %% Layer 3 Guardrails, Human Review & Disagreement Flywheel
    subgraph L3_GUARD["Layer 3: Inline Guardrails, Human Sign-Off & Disagreement Flywheel"]
        GUARD{"Inline Real-Time Guardrails<br/>1. Valid guideline_chunk_id citation?<br/>2. Violates explicit DON'T rule?<br/>3. Prompt injection detected?<br/>4. Confidence >= threshold?"}:::guard

        APPLY["MCP: apply_label (Idempotent)<br/>Keyed on (item_id, guideline_version)<br/>Refuses execution without citation"]:::success
        SAMPLE{"Clean-Path Standing<br/>Audit Sample (20%)"}:::guard
        HUMAN["Human Reviewer Workbench<br/>MCP: flag_for_review<br/>Approve as-is OR Edit + Reasoning"]:::guard

        CONFIRMED["Confirmed Label Store<br/>Promoted to Versioned Long-Term<br/>Exemplar Memory"]:::success
        FLYWHEEL["Disagreement Flywheel Diagnostics<br/>- Section cluster -> Retrieval / clarity gap<br/>- Cross-section category cluster -> Auto-promote to gemini-4-carbon"]:::obs

        FAST & FRONTIER --> GUARD
        ZERO_CALL -->|"flag_for_review (uncovered)"| HUMAN
        GUARD -->|"Blocked / Low Conf / Mandatory Cat"| HUMAN
        GUARD -->|"Clears all gates"| APPLY
        APPLY --> SAMPLE
        SAMPLE -->|"Sampled for false-deflection audit"| HUMAN
        SAMPLE -->|"Unsampled clean pass"| OBS
        HUMAN -->|"Approved or Human-Corrected"| CONFIRMED
        HUMAN -->|"When Edited (system != final)"| FLYWHEEL
        CONFIRMED -.->|"Teaches future passes<br/>(strictly version-gated)"| MEM
        FLYWHEEL -.->|"Category tier override"| ROUTE_DEC
    end
```

---

## Quickstart

### 1. Backend & CLI (Python >= 3.11)

```bash
pip install -r requirements.txt

# Run the full pytest verification suite
pytest -v

# Exercise the CLI end-to-end
python -m app.cli seed --force
python -m app.cli run-batch --program frontier-safety-multimodal
python -m app.cli run-eval --program frontier-safety-multimodal
python -m app.cli diagnostics --program frontier-safety-multimodal
python -m app.cli revise-guideline --program frontier-safety-multimodal --new-version v2.0

# Start the FastAPI server on http://127.0.0.1:8000
uvicorn app.main:app --reload --port 8000
```

### 2. Reviewer & Ops Console (`frontend/`)

```bash
cd frontend
npm install
npm test
npm run build
npm run dev
```

---

## Environment Configuration (`.env.example`)

- `LLM_PROVIDER`: `mock` (default deterministic offline mode) or `gemini` (Google Gemini / `model-gate` OpenAI-compatible `/chat/completions`).
- `UPSTREAM_BASE_URL`: defaults to `https://generativelanguage.googleapis.com/v1beta/openai` (or local `model-gate` proxy URL).
- `FAST_MODEL`: defaults to `gemini-flash-lite-latest`.
- `FRONTIER_MODEL`: defaults to `gemini-4-carbon`.
- `CONFIDENCE_THRESHOLD`: defaults to `0.78`.
- `RELEVANCE_FLOOR`: defaults to `0.22`.
- `CLEAN_AUDIT_SAMPLE_RATE`: defaults to `0.20` (standing clean-path audit trail).
- `MAX_TOOL_RETRIES`: defaults to `3` (bounded retries before routing to `dead_letter_queue`).
