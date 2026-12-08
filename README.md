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

See [`docs/architecture.md`](docs/architecture.md) for the complete layer-by-layer and follow-up walkthrough.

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
