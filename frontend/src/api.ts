import {
  EvalSuiteReport,
  ProgramInfo,
  ProgramOverview,
  RevisionResponse,
  TraceSpan,
} from "./types";

export async function fetchPrograms(): Promise<{ programs: ProgramInfo[] }> {
  const res = await fetch("/api/programs");
  if (!res.ok) throw new Error(`Failed to fetch programs: ${res.status}`);
  return res.json();
}

export async function fetchProgramOverview(
  programId: string,
  version?: string
): Promise<ProgramOverview> {
  const url = version
    ? `/api/programs/${encodeURIComponent(programId)}/overview?guideline_version=${encodeURIComponent(version)}`
    : `/api/programs/${encodeURIComponent(programId)}/overview`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch overview: ${res.status}`);
  return res.json();
}

export async function runProgramBatch(programId: string): Promise<unknown> {
  const res = await fetch(`/api/programs/${encodeURIComponent(programId)}/run-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ section_grouped: true }),
  });
  if (!res.ok) throw new Error(`Batch run failed: ${res.status}`);
  return res.json();
}

export async function runSingleItem(programId: string, itemId: string): Promise<unknown> {
  const res = await fetch(
    `/api/programs/${encodeURIComponent(programId)}/run-item/${encodeURIComponent(itemId)}`,
    { method: "POST" }
  );
  if (!res.ok) throw new Error(`Single item run failed: ${res.status}`);
  return res.json();
}

export async function publishGuidelineRevision(
  programId: string,
  newVersion: string,
  markdownText?: string
): Promise<RevisionResponse> {
  const res = await fetch(
    `/api/programs/${encodeURIComponent(programId)}/guidelines/revise`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        new_version: newVersion,
        markdown_text: markdownText,
        run_selective_relabel: true,
      }),
    }
  );
  if (!res.ok) throw new Error(`Revision failed: ${res.status}`);
  return res.json();
}

export async function submitReviewDecision(
  ticketId: string,
  action: "approve" | "edit",
  finalLabel?: string,
  guidelineChunkId?: string,
  reviewerReasoning?: string
): Promise<unknown> {
  const res = await fetch(`/api/reviews/${encodeURIComponent(ticketId)}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      action,
      final_label: finalLabel,
      guideline_chunk_id: guidelineChunkId,
      reviewer_reasoning: reviewerReasoning || "",
    }),
  });
  if (!res.ok) throw new Error(`Review decision failed: ${res.status}`);
  return res.json();
}

export async function resolveAndReplayDLQ(dlqId: string): Promise<unknown> {
  const res = await fetch(`/api/dlq/${encodeURIComponent(dlqId)}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ replay_with_repaired_stream: true }),
  });
  if (!res.ok) throw new Error(`DLQ resolve failed: ${res.status}`);
  return res.json();
}

export async function runEvalSuite(programId: string): Promise<EvalSuiteReport> {
  const res = await fetch(`/api/programs/${encodeURIComponent(programId)}/eval`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(`Eval run failed: ${res.status}`);
  return res.json();
}

export async function fetchItemTraces(
  programId: string,
  itemId?: string
): Promise<{ spans: TraceSpan[] }> {
  const url = itemId
    ? `/api/programs/${encodeURIComponent(programId)}/traces?item_id=${encodeURIComponent(itemId)}`
    : `/api/programs/${encodeURIComponent(programId)}/traces`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Traces fetch failed: ${res.status}`);
  return res.json();
}
