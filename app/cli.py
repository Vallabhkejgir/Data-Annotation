"""CLI entrypoint for Frontier Labeler (`python -m app.cli ...`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Sequence

from app.agents.orchestrator import LabelingOrchestrator
from app.config import get_settings
from app.evals.suite import EvaluationSuite
from app.knowledge.parser import GuidelineParser
from app.knowledge.revision import GuidelineRevisionEngine
from app.seed.demo_data import (
    FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE,
    seed_demo_data,
)
from app.storage.db import Database


async def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="frontier-labeler",
        description="5-Layer Multimodal Data-Labeling Agent CLI",
    )
    parser.add_argument(
        "--db",
        default=get_settings().sqlite_db_path,
        help="Path to SQLite WAL database file",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    seed_p = sub.add_parser("seed", help="Seed demo programs, guidelines, and multimodal items")
    seed_p.add_argument("--force", action="store_true", help="Overwrite existing demo records")

    batch_p = sub.add_parser("run-batch", help="Run section-grouped batch labeling on a program")
    batch_p.add_argument("--program", default="frontier-safety-multimodal")
    batch_p.add_argument("--version", default=None)

    eval_p = sub.add_parser("run-eval", help="Run the 6-dimension evaluation suite and rollout gate")
    eval_p.add_argument("--program", default="frontier-safety-multimodal")
    eval_p.add_argument("--version", default=None)

    rev_p = sub.add_parser("revise-guideline", help="Ingest v2.0 revision and selectively relabel changed sections")
    rev_p.add_argument("--program", default="frontier-safety-multimodal")
    rev_p.add_argument("--new-version", default="v2.0")

    diag_p = sub.add_parser("diagnostics", help="Inspect disagreement flywheel clusters and prefix cache metrics")
    diag_p.add_argument("--program", default="frontier-safety-multimodal")

    args = parser.parse_args(argv)
    db = Database(args.db)
    orchestrator = LabelingOrchestrator(db)

    if args.command == "seed":
        res = seed_demo_data(db, force=args.force)
        print(json.dumps(res, indent=2))
        return 0

    # Ensure demo data exists before operational commands
    seed_demo_data(db, force=False)

    if args.command == "run-batch":
        outcomes = await orchestrator.run_batch(
            program_id=args.program,
            guideline_version=args.version,
            section_grouped=True,
        )
        metrics = orchestrator.prefix_cache.get_metrics(args.program, args.version)
        summary = {
            "program_id": args.program,
            "processed": len(outcomes),
            "outcomes": [
                {
                    "item_id": o.item_id,
                    "modality": o.modality,
                    "outcome": o.outcome,
                    "tier": o.routing.tier,
                    "label": o.applied_label.label if o.applied_label else None,
                    "cited_chunk": (
                        o.applied_label.guideline_chunk_id
                        if o.applied_label
                        else None
                    ),
                    "ticket_reason": (
                        o.review_ticket.reason_code if o.review_ticket else None
                    ),
                    "dlq_id": o.dlq_record.dlq_id if o.dlq_record else None,
                }
                for o in outcomes
            ],
            "prefix_cache": metrics.model_dump(),
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "run-eval":
        suite = EvaluationSuite(db, orchestrator)
        report = await suite.run_full_suite(
            program_id=args.program,
            guideline_version=args.version,
        )
        print(json.dumps(report.model_dump(), indent=2))
        return 0 if report.passed else 1

    if args.command == "revise-guideline":
        prog = db.get_program(args.program)
        old_ver = str(prog["active_version"]) if prog else "v1.0"
        g_parser = GuidelineParser()
        parsed = g_parser.parse(
            args.program, args.new_version, FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE
        )
        old_chunks = db.get_guideline_chunks(args.program, old_ver)
        rev_engine = GuidelineRevisionEngine(db)
        diff = rev_engine.diff_chunk_lists(
            program_id=args.program,
            old_version=old_ver,
            new_version=args.new_version,
            old_chunks=old_chunks,
            new_chunks=parsed.chunks,
        )
        db.save_guideline_version(
            program_id=args.program,
            guideline_version=args.new_version,
            raw_markdown=FRONTIER_SAFETY_GUIDELINE_V2_TEMPLATE,
            chunks=parsed.chunks,
            quarantined=parsed.quarantined_segments,
            set_active=True,
        )
        relabeled = await orchestrator.run_batch(
            program_id=args.program,
            item_ids=diff.impacted_item_ids,
            guideline_version=args.new_version,
            section_grouped=True,
        )
        print(
            json.dumps(
                {
                    "diff": diff.model_dump(),
                    "selectively_relabeled_count": len(relabeled),
                    "selectively_relabeled_items": [o.item_id for o in relabeled],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "diagnostics":
        flywheel = orchestrator.flywheel.analyze_program(program_id=args.program)
        cache_metrics = orchestrator.prefix_cache.get_metrics(args.program)
        print(
            json.dumps(
                {
                    "flywheel": flywheel.model_dump(),
                    "prefix_cache": cache_metrics.model_dump(),
                },
                indent=2,
            )
        )
        return 0

    return 1


def main() -> None:
    sys.exit(asyncio.run(_run_cli()))


if __name__ == "__main__":
    main()
