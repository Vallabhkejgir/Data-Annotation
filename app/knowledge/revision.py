"""Structural guideline diffing and selective re-labeling engine (Follow-up 2)."""

from __future__ import annotations

from app.models.schemas import GuidelineChunk, GuidelineRevisionDiff, SectionChange
from app.storage.db import Database


class GuidelineRevisionEngine:
    """Computes structural section diffs between versions and identifies impacted items."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def diff_versions(
        self,
        program_id: str,
        old_version: str,
        new_version: str,
    ) -> GuidelineRevisionDiff:
        old_chunks = self.db.get_guideline_chunks(program_id, old_version)
        new_chunks = self.db.get_guideline_chunks(program_id, new_version)
        return self.diff_chunk_lists(
            program_id=program_id,
            old_version=old_version,
            new_version=new_version,
            old_chunks=old_chunks,
            new_chunks=new_chunks,
        )

    def diff_chunk_lists(
        self,
        *,
        program_id: str,
        old_version: str,
        new_version: str,
        old_chunks: list[GuidelineChunk],
        new_chunks: list[GuidelineChunk],
    ) -> GuidelineRevisionDiff:
        old_by_key = {c.section_key: c for c in old_chunks}
        new_by_key = {c.section_key: c for c in new_chunks}

        all_keys = sorted(set(old_by_key.keys()) | set(new_by_key.keys()))

        added: list[SectionChange] = []
        modified: list[SectionChange] = []
        removed: list[SectionChange] = []
        unchanged: list[SectionChange] = []
        impacted_old_chunk_ids: set[str] = set()
        impacted_section_keys: set[str] = set()

        for key in all_keys:
            old_c = old_by_key.get(key)
            new_c = new_by_key.get(key)
            if old_c is None and new_c is not None:
                added.append(
                    SectionChange(
                        section_key=key,
                        chunk_type=new_c.chunk_type,
                        change_type="added",
                        new_chunk_id=new_c.chunk_id,
                        new_hash=new_c.content_hash,
                        summary=f"Added section {key} ({new_c.title})",
                    )
                )
            elif old_c is not None and new_c is None:
                removed.append(
                    SectionChange(
                        section_key=key,
                        chunk_type=old_c.chunk_type,
                        change_type="removed",
                        old_chunk_id=old_c.chunk_id,
                        old_hash=old_c.content_hash,
                        summary=f"Removed section {key} ({old_c.title})",
                    )
                )
                impacted_old_chunk_ids.add(old_c.chunk_id)
                impacted_section_keys.add(key)
            elif old_c is not None and new_c is not None:
                if (
                    old_c.content_hash != new_c.content_hash
                    or old_c.chunk_type != new_c.chunk_type
                ):
                    modified.append(
                        SectionChange(
                            section_key=key,
                            chunk_type=new_c.chunk_type,
                            change_type="modified",
                            old_chunk_id=old_c.chunk_id,
                            new_chunk_id=new_c.chunk_id,
                            old_hash=old_c.content_hash,
                            new_hash=new_c.content_hash,
                            summary=f"Modified section {key} ({new_c.title})",
                        )
                    )
                    impacted_old_chunk_ids.add(old_c.chunk_id)
                    impacted_section_keys.add(key)
                else:
                    unchanged.append(
                        SectionChange(
                            section_key=key,
                            chunk_type=new_c.chunk_type,
                            change_type="unchanged",
                            old_chunk_id=old_c.chunk_id,
                            new_chunk_id=new_c.chunk_id,
                            old_hash=old_c.content_hash,
                            new_hash=new_c.content_hash,
                            summary=f"Unchanged section {key} ({new_c.title})",
                        )
                    )

        # Find ONLY previously labeled items in old_version whose citation matches an impacted chunk
        old_labels = self.db.list_applied_labels(program_id, old_version)
        impacted_items: list[str] = []
        for lbl in old_labels:
            cited_section = lbl.guideline_chunk_id.split(":")[-1]
            if (
                lbl.guideline_chunk_id in impacted_old_chunk_ids
                or cited_section in impacted_section_keys
            ):
                impacted_items.append(lbl.item_id)

        return GuidelineRevisionDiff(
            program_id=program_id,
            old_version=old_version,
            new_version=new_version,
            added_sections=added,
            modified_sections=modified,
            removed_sections=removed,
            unchanged_sections=unchanged,
            impacted_chunk_ids=sorted(impacted_old_chunk_ids),
            impacted_item_ids=sorted(set(impacted_items)),
        )
