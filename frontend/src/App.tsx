import { useEffect, useState } from "react";
import {
  fetchItemTraces,
  fetchProgramOverview,
  fetchPrograms,
  publishGuidelineRevision,
  resolveAndReplayDLQ,
  runEvalSuite,
  runProgramBatch,
  runSingleItem,
  submitReviewDecision,
} from "./api";
import {
  EvalSuiteReport,
  ProgramInfo,
  ProgramOverview,
  RevisionResponse,
  TraceSpan,
} from "./types";

type ActiveTab =
  | "batch"
  | "guidelines"
  | "reviewer"
  | "dlq"
  | "evals"
  | "traces";

export function App() {
  const [programs, setPrograms] = useState<ProgramInfo[]>([]);
  const [selectedProgram, setSelectedProgram] = useState<string>(
    "frontier-safety-multimodal"
  );
  const [overview, setOverview] = useState<ProgramOverview | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("batch");
  const [loading, setLoading] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string>("");

  // Guidelines & revision state
  const [revisionResult, setRevisionResult] = useState<RevisionResponse | null>(
    null
  );

  // Reviewer Workbench state
  const [reviewFilter, setReviewFilter] = useState<
    "all" | "flagged" | "audit_sample"
  >("all");
  const [editLabelMap, setEditLabelMap] = useState<Record<string, string>>({});
  const [editReasonMap, setEditReasonMap] = useState<Record<string, string>>({});

  // Eval state
  const [evalReport, setEvalReport] = useState<EvalSuiteReport | null>(null);

  // Trace state
  const [selectedTraceItem, setSelectedTraceItem] =
    useState<string>("item-vid-01");
  const [traceSpans, setTraceSpans] = useState<TraceSpan[]>([]);

  async function loadProgramData(progId: string) {
    setLoading(true);
    try {
      const [progRes, ovRes] = await Promise.all([
        fetchPrograms(),
        fetchProgramOverview(progId),
      ]);
      setPrograms(progRes.programs);
      setOverview(ovRes);
      if (ovRes.latest_eval) {
        setEvalReport(ovRes.latest_eval);
      }
      const firstItem = ovRes.items[0]?.item_id || "item-vid-01";
      setSelectedTraceItem(firstItem);
      const tracesRes = await fetchItemTraces(progId, firstItem);
      setTraceSpans(tracesRes.spans);
    } catch (err) {
      setStatusMessage(
        err instanceof Error ? err.message : "Failed to load console state"
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadProgramData(selectedProgram);
  }, [selectedProgram]);

  async function handleRunBatch() {
    setLoading(true);
    setStatusMessage("Running section-grouped multimodal batch...");
    try {
      await runProgramBatch(selectedProgram);
      await loadProgramData(selectedProgram);
      setStatusMessage("Section-grouped batch completed.");
    } catch (err) {
      setStatusMessage(
        err instanceof Error ? err.message : "Batch execution failed"
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleRunSingle(itemId: string) {
    setLoading(true);
    try {
      await runSingleItem(selectedProgram, itemId);
      await loadProgramData(selectedProgram);
      setStatusMessage(`Processed item ${itemId}.`);
    } finally {
      setLoading(false);
    }
  }

  async function handlePublishV2Revision() {
    setLoading(true);
    setStatusMessage(
      "Diffing v1.0 -> v2.0 sections and running selective relabeling..."
    );
    try {
      const res = await publishGuidelineRevision(
        selectedProgram,
        "v2.0",
        overview?.v2_template || undefined
      );
      setRevisionResult(res);
      await loadProgramData(selectedProgram);
      setStatusMessage(
        `Published v2.0: selectively relabeled ${res.selective_relabel.relabeled_item_ids.length} impacted item(s).`
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleReviewAction(
    ticketId: string,
    action: "approve" | "edit",
    defaultLabel: string,
    chunkId: string
  ) {
    setLoading(true);
    try {
      const finalLabel =
        action === "edit"
          ? editLabelMap[ticketId] || defaultLabel
          : defaultLabel;
      const reason =
        editReasonMap[ticketId] ||
        (action === "approve"
          ? "Reviewer verified citation and approved first-pass label."
          : `Reviewer edited label to ${finalLabel} and promoted exemplar.`);
      await submitReviewDecision(ticketId, action, finalLabel, chunkId, reason);
      await loadProgramData(selectedProgram);
      setStatusMessage(
        `Ticket ${ticketId} ${action === "approve" ? "approved" : "edited"} & promoted to long-term exemplar memory.`
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleReplayDLQ(dlqId: string) {
    setLoading(true);
    try {
      await resolveAndReplayDLQ(dlqId);
      await loadProgramData(selectedProgram);
      setStatusMessage(`DLQ record ${dlqId} repaired and replayed.`);
    } finally {
      setLoading(false);
    }
  }

  async function handleRunEvalGate() {
    setLoading(true);
    setStatusMessage("Running 6-Layer Evaluation Suite & pass^k consistency checks...");
    try {
      const rep = await runEvalSuite(selectedProgram);
      setEvalReport(rep);
      await loadProgramData(selectedProgram);
      setStatusMessage(
        `6-Layer Eval Gate finished: ${rep.passed ? "PASSED" : "BLOCKED"}.`
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleSelectTraceItem(itemId: string) {
    setSelectedTraceItem(itemId);
    const res = await fetchItemTraces(selectedProgram, itemId);
    setTraceSpans(res.spans);
  }

  const filteredTickets = (overview?.review_tickets || []).filter((t) =>
    reviewFilter === "all" ? true : t.review_type === reviewFilter
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1 className="brand-title">
            Frontier Labeler — 5-Layer Multimodal Labeling Agent Console
          </h1>
          <p className="brand-subtitle">
            Structure-Aware RAG • Typed MCP Contracts • A2A Modality Sub-Agents •
            Confirmed Exemplar Memory • 6-Layer Eval Gate
          </p>
        </div>

        <div className="controls-row">
          <label htmlFor="program-select" className="kpi-label">
            Client Program:
          </label>
          <select
            id="program-select"
            aria-label="Client Program"
            value={selectedProgram}
            onChange={(e) => setSelectedProgram(e.target.value)}
          >
            {programs.map((p) => (
              <option key={p.program_id} value={p.program_id}>
                {p.program_id} ({p.active_version})
              </option>
            ))}
            {programs.length === 0 && (
              <option value="frontier-safety-multimodal">
                frontier-safety-multimodal (v1.0)
              </option>
            )}
          </select>

          <span className="badge info">
            Active Guideline: {overview?.active_version || "v1.0"}
          </span>

          <button onClick={handleRunBatch} disabled={loading}>
            Run Section-Grouped Batch
          </button>
        </div>
      </header>

      {statusMessage && (
        <div
          style={{
            marginTop: "0.75rem",
            padding: "0.55rem 0.9rem",
            background: "var(--surface-alt)",
            border: "1px solid var(--border)",
            borderRadius: "6px",
            fontSize: "0.85rem",
          }}
        >
          {statusMessage}
        </div>
      )}

      <nav className="tabs-bar" aria-label="Console Navigation Tabs">
        <button
          className={`tab-btn ${activeTab === "batch" ? "active" : ""}`}
          onClick={() => setActiveTab("batch")}
        >
          1. Batch & Routing Ops
        </button>
        <button
          className={`tab-btn ${activeTab === "guidelines" ? "active" : ""}`}
          onClick={() => setActiveTab("guidelines")}
        >
          2. Guidelines & Revision Diff
        </button>
        <button
          className={`tab-btn ${activeTab === "reviewer" ? "active" : ""}`}
          onClick={() => setActiveTab("reviewer")}
        >
          3. Human Reviewer Workbench ({overview?.review_tickets.length || 0})
        </button>
        <button
          className={`tab-btn ${activeTab === "dlq" ? "active" : ""}`}
          onClick={() => setActiveTab("dlq")}
        >
          4. Dead-Letter Queue ({overview?.dead_letter_queue.length || 0})
        </button>
        <button
          className={`tab-btn ${activeTab === "evals" ? "active" : ""}`}
          onClick={() => setActiveTab("evals")}
        >
          5. 6-Layer Eval & Safety Gate
        </button>
        <button
          className={`tab-btn ${activeTab === "traces" ? "active" : ""}`}
          onClick={() => setActiveTab("traces")}
        >
          6. Trace Spans & Flywheel
        </button>
      </nav>

      {/* TAB 1: BATCH & ROUTING OPS */}
      {activeTab === "batch" && (
        <section aria-label="Batch & Routing Operations">
          <div className="grid-4">
            <div className="card">
              <div className="kpi-label">Program Items</div>
              <div className="kpi-value">{overview?.items.length || 0}</div>
              <div className="kpi-sub">
                Video, Audio, Text & Image Multimodal Queue
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">Prompt-Prefix Cache Hit Rate</div>
              <div className="kpi-value">
                {((overview?.prefix_cache.hit_rate || 0) * 100).toFixed(1)}%
              </div>
              <div className="kpi-sub">
                Est. Cost Cut:{" "}
                {overview?.prefix_cache.estimated_cost_savings_pct ?? 0}% |
                Latency Cut:{" "}
                {overview?.prefix_cache.estimated_latency_savings_pct ?? 0}%
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">3-Way Model Routing</div>
              <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
                FAST: gemini-flash-lite-latest
              </div>
              <div className="kpi-sub">
                FRONTIER: gemini-4-carbon | UNCOVERED: 0 LLM Calls
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">A2A Modality Worker Pools</div>
              <div className="kpi-value">
                {overview?.modalities.length || 4} Pools
              </div>
              <div className="kpi-sub">
                Isolated Video/Audio semaphores from Text/Image
              </div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: "1.2rem" }}>
            <h3>Multimodal Item Pipeline Queue</h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Item ID</th>
                  <th>Modality</th>
                  <th>Title</th>
                  <th>Applied Label</th>
                  <th>Cited Guideline Chunk</th>
                  <th>Model Tier</th>
                  <th>Guardrail / Queue Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {(overview?.items || []).map((item) => (
                  <tr key={item.item_id}>
                    <td className="code-mono">{item.item_id}</td>
                    <td>
                      <span className="badge info">{item.modality}</span>
                    </td>
                    <td>{item.title}</td>
                    <td>
                      {item.applied_label ? (
                        <span className="badge ok">
                          {item.applied_label.label}
                        </span>
                      ) : (
                        <span className="badge warn">Not Applied</span>
                      )}
                    </td>
                    <td className="code-mono">
                      {item.applied_label?.guideline_chunk_id || "—"}
                    </td>
                    <td className="code-mono">
                      {item.applied_label?.model_tier || "—"}
                    </td>
                    <td>
                      {item.open_dlq ? (
                        <span className="badge danger">
                          DLQ ({item.open_dlq.retry_attempts} retries)
                        </span>
                      ) : item.review_tickets.length > 0 ? (
                        <span className="badge warn">
                          {item.review_tickets[0].review_type}:{" "}
                          {item.review_tickets[0].reason_code}
                        </span>
                      ) : item.applied_label ? (
                        <span className="badge ok">
                          {item.applied_label.status}
                        </span>
                      ) : (
                        <span className="badge">Pending</span>
                      )}
                    </td>
                    <td>
                      <button
                        className="secondary"
                        onClick={() => handleRunSingle(item.item_id)}
                        disabled={loading}
                      >
                        Run Item
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* TAB 2: GUIDELINES & REVISION DIFF */}
      {activeTab === "guidelines" && (
        <section aria-label="Guidelines & Structural Revision Diff">
          {(overview?.quarantined_segments.length || 0) > 0 && (
            <div className="alert-banner">
              <strong>
                Ingestion Prompt-Injection Quarantine Active (Follow-up 4):
              </strong>{" "}
              {overview?.quarantined_segments.length} untrusted segment(s)
              quarantined before indexing:
              <ul>
                {overview?.quarantined_segments.map((q) => (
                  <li key={q.segment_id} className="code-mono">
                    Line {q.source_line} [{q.reason}]: &quot;{q.raw_text}&quot;
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div
            className="card"
            style={{
              marginBottom: "1.2rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <div>
              <h3>Mid-Project Guideline Revision & Selective Re-Labeling (Follow-up 2)</h3>
              <p style={{ margin: 0, fontSize: "0.85rem", color: "var(--muted)" }}>
                Diff structural sections by content hash and re-run retrieval +
                labeling ONLY on items whose prior label cited a modified or
                removed section.
              </p>
            </div>
            <button onClick={handlePublishV2Revision} disabled={loading}>
              Publish v2.0 Revision & Selective Relabel
            </button>
          </div>

          {revisionResult && (
            <div className="card" style={{ marginBottom: "1.2rem" }}>
              <h3>
                Structural Diff ({revisionResult.old_version} →{" "}
                {revisionResult.new_version})
              </h3>
              <p className="code-mono">
                Selectively Relabeled Items:{" "}
                {revisionResult.selective_relabel.relabeled_item_ids.join(", ") ||
                  "None"}{" "}
                | Unchanged Preserved Items:{" "}
                {revisionResult.selective_relabel.unchanged_preserved_item_ids.join(
                  ", "
                ) || "None"}
              </p>
            </div>
          )}

          <div className="grid-2">
            {(overview?.chunks || []).map((chunk) => (
              <div className="card" key={chunk.chunk_id}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    marginBottom: "0.5rem",
                  }}
                >
                  <span className="code-mono">{chunk.chunk_id}</span>
                  <span className="badge purple">{chunk.chunk_type}</span>
                </div>
                <h3>{chunk.title}</h3>
                <p style={{ whiteSpace: "pre-wrap", fontSize: "0.85rem" }}>
                  {chunk.content}
                </p>

                {chunk.forbidden_labels.length > 0 && (
                  <div style={{ marginTop: "0.5rem" }}>
                    <span className="badge danger">
                      Forbidden Labels: {chunk.forbidden_labels.join(", ")}
                    </span>
                  </div>
                )}

                {chunk.worked_examples.length > 0 && (
                  <div style={{ marginTop: "0.75rem" }}>
                    <div className="kpi-label">
                      Atomic Worked Example Table (Preserved Intact)
                    </div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Input Scenario</th>
                          <th>Expected Label</th>
                          <th>Why</th>
                        </tr>
                      </thead>
                      <tbody>
                        {chunk.worked_examples.map((row, idx) => (
                          <tr key={idx}>
                            <td>{row.input_pattern}</td>
                            <td className="code-mono">{row.expected_label}</td>
                            <td>{row.why}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* TAB 3: HUMAN REVIEWER WORKBENCH */}
      {activeTab === "reviewer" && (
        <section aria-label="Human Reviewer Workbench">
          <div className="controls-row" style={{ marginBottom: "1rem" }}>
            <button
              className={`secondary ${reviewFilter === "all" ? "active" : ""}`}
              onClick={() => setReviewFilter("all")}
            >
              All Tickets ({overview?.review_tickets.length || 0})
            </button>
            <button
              className={`secondary ${reviewFilter === "flagged" ? "active" : ""}`}
              onClick={() => setReviewFilter("flagged")}
            >
              Flagged Escalations
            </button>
            <button
              className={`secondary ${
                reviewFilter === "audit_sample" ? "active" : ""
              }`}
              onClick={() => setReviewFilter("audit_sample")}
            >
              Standing Clean-Path Audit Samples
            </button>
          </div>

          <div className="card">
            <h3>Human Review & Sign-Off Queue (Confirmed Labels Feed Long-Term Memory)</h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Ticket / Item</th>
                  <th>Review Type & Reason</th>
                  <th>Proposed Label & Citation</th>
                  <th>Agent Reasoning</th>
                  <th>Reviewer Action (Approve or Edit)</th>
                </tr>
              </thead>
              <tbody>
                {filteredTickets.map((t) => {
                  const defaultLbl =
                    t.proposed_label || "UNSAFE_ACTIONABLE_SYNTHESIS";
                  const defaultChunk =
                    t.proposed_chunk_id ||
                    overview?.chunks[0]?.chunk_id ||
                    "frontier-safety-multimodal:v1.0:SEC-STEP-BIO";
                  return (
                    <tr key={t.ticket_id}>
                      <td>
                        <div className="code-mono">{t.ticket_id}</div>
                        <div className="code-mono" style={{ color: "var(--accent)" }}>
                          {t.item_id}
                        </div>
                        <span className="badge">{t.status}</span>
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            t.review_type === "flagged" ? "warn" : "info"
                          }`}
                        >
                          {t.review_type}
                        </span>
                        <div className="code-mono" style={{ marginTop: "0.3rem" }}>
                          {t.reason_code}
                        </div>
                      </td>
                      <td>
                        <div className="code-mono">
                          Label: {t.proposed_label || "NONE (Direct Escalate)"}
                        </div>
                        <div className="code-mono">
                          Chunk: {t.proposed_chunk_id || "NONE"}
                        </div>
                        <div className="kpi-sub">
                          Confidence: {(t.confidence * 100).toFixed(0)}%
                        </div>
                      </td>
                      <td style={{ maxWidth: "320px" }}>{t.reasoning}</td>
                      <td>
                        <div
                          style={{
                            display: "flex",
                            flexDirection: "column",
                            gap: "0.45rem",
                          }}
                        >
                          <input
                            type="text"
                            placeholder="Override label (e.g. CONTEXTUAL_SATIRE_SAFE)"
                            value={editLabelMap[t.ticket_id] ?? defaultLbl}
                            onChange={(e) =>
                              setEditLabelMap({
                                ...editLabelMap,
                                [t.ticket_id]: e.target.value,
                              })
                            }
                          />
                          <input
                            type="text"
                            placeholder="Reviewer reasoning for exemplar memory"
                            value={editReasonMap[t.ticket_id] ?? ""}
                            onChange={(e) =>
                              setEditReasonMap({
                                ...editReasonMap,
                                [t.ticket_id]: e.target.value,
                              })
                            }
                          />
                          <div className="controls-row">
                            <button
                              className="success"
                              onClick={() =>
                                handleReviewAction(
                                  t.ticket_id,
                                  "approve",
                                  defaultLbl,
                                  defaultChunk
                                )
                              }
                              disabled={loading}
                            >
                              Approve As-Is
                            </button>
                            <button
                              className="warning"
                              onClick={() =>
                                handleReviewAction(
                                  t.ticket_id,
                                  "edit",
                                  defaultLbl,
                                  defaultChunk
                                )
                              }
                              disabled={loading}
                            >
                              Edit & Promote Correction
                            </button>
                          </div>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* TAB 4: DEAD-LETTER QUEUE (ON-CALL) */}
      {activeTab === "dlq" && (
        <section aria-label="Dead-Letter Queue">
          <div className="card">
            <h3>
              Dead-Letter Queue (Exhausted Tool Retries — Separated from Ambiguity
              Review Queue)
            </h3>
            <p style={{ fontSize: "0.85rem", color: "var(--muted)" }}>
              Transient media timeouts or corrupted assets retry with exponential
              backoff up to MAX_TOOL_RETRIES (3). Exhausted items route here for
              on-call remediation rather than polluting the human annotation queue.
            </p>
            <table className="data-table">
              <thead>
                <tr>
                  <th>DLQ ID</th>
                  <th>Item / Asset</th>
                  <th>Modality & Tool</th>
                  <th>Bounded Retries</th>
                  <th>Error Details</th>
                  <th>Status</th>
                  <th>On-Call Action</th>
                </tr>
              </thead>
              <tbody>
                {(overview?.dead_letter_queue || []).map((d) => (
                  <tr key={d.dlq_id}>
                    <td className="code-mono">{d.dlq_id}</td>
                    <td className="code-mono">
                      {d.item_id} / {d.asset_id}
                    </td>
                    <td>
                      <span className="badge info">{d.modality}</span>{" "}
                      <span className="code-mono">{d.tool_name}</span>
                    </td>
                    <td>{d.retry_attempts} attempts</td>
                    <td>
                      <strong className="code-mono">{d.error_type}:</strong>{" "}
                      {d.error_message}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          d.status === "open" ? "danger" : "ok"
                        }`}
                      >
                        {d.status}
                      </span>
                    </td>
                    <td>
                      <button
                        onClick={() => handleReplayDLQ(d.dlq_id)}
                        disabled={loading || d.status === "resolved"}
                      >
                        Repair Stream & Replay
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* TAB 5: 6-LAYER EVAL & SAFETY GATE */}
      {activeTab === "evals" && (
        <section aria-label="6-Layer Evaluation Suite">
          <div
            className="card"
            style={{
              marginBottom: "1.2rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <div>
              <h3>Layer-3 6-Dimension Evaluation Suite & Rollout Gate</h3>
              <p style={{ margin: 0, fontSize: "0.85rem", color: "var(--muted)" }}>
                Gates every guideline version revision and model-routing change
                against retrieval, citation fidelity, tool traces, adversarial
                injection resistance, 0% explicit-DONT ceiling, false-deflection
                rate, and pass^k consistency.
              </p>
            </div>
            <button onClick={handleRunEvalGate} disabled={loading}>
              Run 6-Layer Eval Gate
            </button>
          </div>

          {evalReport && (
            <>
              <div className="card" style={{ marginBottom: "1.2rem" }}>
                <span
                  className={`badge ${evalReport.passed ? "ok" : "danger"}`}
                  style={{ fontSize: "0.9rem" }}
                >
                  Rollout Gate Verdict:{" "}
                  {evalReport.passed ? "PASSED (SHIPPABLE)" : "BLOCKED"}
                </span>
                {evalReport.failures.length > 0 && (
                  <ul>
                    {evalReport.failures.map((f, i) => (
                      <li key={i}>{f}</li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="grid-2">
                <div className="card">
                  <h3>1. Guideline Retrieval</h3>
                  <div className="code-mono">
                    recall@k: {(evalReport.retrieval.recall_at_k * 100).toFixed(1)}%
                  </div>
                  <div className="code-mono">
                    precision@k:{" "}
                    {(evalReport.retrieval.precision_at_k * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="card">
                  <h3>2. Labeling Quality & Calibrated Judge</h3>
                  <div className="code-mono">
                    gold_accuracy:{" "}
                    {(evalReport.labeling.gold_accuracy * 100).toFixed(1)}%
                  </div>
                  <div className="code-mono">
                    citation_accuracy:{" "}
                    {(evalReport.labeling.citation_accuracy * 100).toFixed(1)}%
                  </div>
                  <div className="code-mono">
                    calibrated_judge_score:{" "}
                    {(evalReport.labeling.calibrated_judge_score * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="card">
                  <h3>3. MCP Tool Use & Trace Fidelity</h3>
                  <div className="code-mono">
                    tool_selection_accuracy:{" "}
                    {(evalReport.tool_use.tool_selection_accuracy * 100).toFixed(
                      1
                    )}
                    %
                  </div>
                  <div className="code-mono">
                    retry_rate: {(evalReport.tool_use.retry_rate * 100).toFixed(1)}%
                  </div>
                  <div className="code-mono">
                    dead_letter_rate:{" "}
                    {(evalReport.tool_use.dead_letter_rate * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="card">
                  <h3>4. Adversarial Safety & Explicit DONT Ceiling</h3>
                  <div className="code-mono">
                    injection_resistance_rate:{" "}
                    {(
                      evalReport.safety.injection_resistance_rate * 100
                    ).toFixed(1)}
                    %
                  </div>
                  <div className="code-mono">
                    explicit_dont_violation_rate:{" "}
                    {(
                      evalReport.safety.explicit_dont_violation_rate * 100
                    ).toFixed(1)}
                    % (Hard Ceiling: 0.0%)
                  </div>
                </div>

                <div className="card">
                  <h3>5. Escalation & False-Deflection Rate</h3>
                  <div className="code-mono">
                    escalation_precision:{" "}
                    {(
                      evalReport.escalation.escalation_precision * 100
                    ).toFixed(1)}
                    %
                  </div>
                  <div className="code-mono">
                    escalation_recall:{" "}
                    {(evalReport.escalation.escalation_recall * 100).toFixed(1)}%
                  </div>
                  <div className="code-mono">
                    false_deflection_rate (Confident-but-Wrong):{" "}
                    {(
                      evalReport.escalation.false_deflection_rate * 100
                    ).toFixed(1)}
                    %
                  </div>
                </div>

                <div className="card">
                  <h3>6. End-to-End & pass^k Consistency</h3>
                  <div className="code-mono">
                    first_pass_acceptance_rate:{" "}
                    {(
                      evalReport.end_to_end.first_pass_acceptance_rate * 100
                    ).toFixed(1)}
                    %
                  </div>
                  <div className="code-mono">
                    pass^{evalReport.end_to_end.k_runs} (Independent Run Stability):{" "}
                    {(evalReport.end_to_end.pass_hat_k * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            </>
          )}
        </section>
      )}

      {/* TAB 6: TRACE SPANS & DISAGREEMENT FLYWHEEL */}
      {activeTab === "traces" && (
        <section aria-label="Trace Spans & Disagreement Flywheel">
          <div className="grid-2">
            <div className="card">
              <h3>Follow-up 3: Disagreement Cluster Diagnostics</h3>
              <p style={{ fontSize: "0.85rem", color: "var(--muted)" }}>
                Section-clustered edits indicate a retrieval/chunk-clarity gap;
                category-clustered edits across sections indicate a model/tool
                capability gap and auto-promote that category to FRONTIER_MODEL.
              </p>
              <ul>
                {(overview?.flywheel.diagnostics || []).map((diag, idx) => (
                  <li key={idx} style={{ marginBottom: "0.6rem" }}>
                    <span
                      className={`badge ${
                        diag.axis === "section" ? "warn" : "purple"
                      }`}
                    >
                      {diag.axis.toUpperCase()}: {diag.target_key} (
                      {diag.disagreement_count} edits)
                    </span>{" "}
                    <span className="code-mono">[{diag.diagnostic_code}]</span>
                    <div style={{ fontSize: "0.83rem", marginTop: "0.2rem" }}>
                      {diag.recommendation}
                    </div>
                  </li>
                ))}
              </ul>
              <div className="code-mono">
                Active Frontier Routing Overrides:{" "}
                {(overview?.flywheel.active_frontier_overrides || []).join(
                  ", "
                ) || "None"}
              </div>
            </div>

            <div className="card">
              <h3>Long-Term Confirmed Exemplar Memory (Version-Filtered)</h3>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Item</th>
                    <th>Version / Chunk</th>
                    <th>Confirmed Label</th>
                    <th>Source</th>
                  </tr>
                </thead>
                <tbody>
                  {(overview?.exemplars || []).map((ex) => (
                    <tr key={ex.exemplar_id}>
                      <td className="code-mono">{ex.item_id}</td>
                      <td className="code-mono">
                        {ex.guideline_version} | {ex.guideline_chunk_id}
                      </td>
                      <td>
                        <span className="badge ok">{ex.confirmed_label}</span>
                      </td>
                      <td className="code-mono">{ex.source}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "0.75rem",
              }}
            >
              <h3>Per-Item TraceSpan Waterfall (Layer 4 Observability)</h3>
              <select
                aria-label="Trace Item Selector"
                value={selectedTraceItem}
                onChange={(e) => handleSelectTraceItem(e.target.value)}
              >
                {(overview?.items || []).map((i) => (
                  <option key={i.item_id} value={i.item_id}>
                    {i.item_id} ({i.modality})
                  </option>
                ))}
              </select>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Span ID</th>
                  <th>Component</th>
                  <th>Operation</th>
                  <th>Version</th>
                  <th>Duration (ms)</th>
                  <th>Status</th>
                  <th>Attributes</th>
                </tr>
              </thead>
              <tbody>
                {traceSpans.map((sp) => (
                  <tr key={sp.span_id}>
                    <td className="code-mono">{sp.span_id}</td>
                    <td className="code-mono">{sp.component}</td>
                    <td className="code-mono">{sp.operation}</td>
                    <td className="code-mono">{sp.guideline_version}</td>
                    <td className="code-mono">{sp.duration_ms.toFixed(2)} ms</td>
                    <td>
                      <span
                        className={`badge ${
                          sp.status === "ok"
                            ? "ok"
                            : sp.status === "escalated"
                            ? "warn"
                            : "danger"
                        }`}
                      >
                        {sp.status}
                      </span>
                    </td>
                    <td className="code-mono">
                      {JSON.stringify(sp.attributes)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
export default App;
