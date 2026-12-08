"""Append-only provenance event log and explanation builder."""

from __future__ import annotations

from typing import Any, Optional

from memorymesh.schema import Decision, Fact, FactStatus, ProvenanceEvent, utc_now
from memorymesh.similarity import normalize_entity


class ProvenanceLog:
    """Maintains an immutable, append-only audit log of all memory transitions."""

    def __init__(self, events: Optional[list[ProvenanceEvent]] = None) -> None:
        self._events: list[ProvenanceEvent] = list(events or [])

    def record(
        self,
        action: str,
        fact_id: str,
        actor: str,
        source_type: str,
        reason: str,
        target_fact_id: Optional[str] = None,
        before_state: Optional[dict[str, Any]] = None,
        after_state: Optional[dict[str, Any]] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> ProvenanceEvent:
        """Append a new ProvenanceEvent and return it."""
        event = ProvenanceEvent(
            timestamp=utc_now(),
            action=action,
            fact_id=fact_id,
            target_fact_id=target_fact_id,
            actor=actor,
            source_type=source_type,
            before_state=before_state,
            after_state=after_state,
            reason=reason,
            details=details or {},
        )
        self._events.append(event)
        return event

    def record_decision(
        self,
        decision: Decision,
        new_fact: Fact,
        before_target: Optional[dict[str, Any]] = None,
        after_target: Optional[dict[str, Any]] = None,
    ) -> ProvenanceEvent:
        """Convenience helper to log a Decision transition."""
        return self.record(
            action=decision.action.value,
            fact_id=decision.fact_id,
            target_fact_id=decision.target_fact_id,
            actor=new_fact.source.name,
            source_type=new_fact.source.type.value,
            before_state=before_target,
            after_state=after_target or new_fact.model_dump(mode="json"),
            reason=decision.reason,
            details={
                "score_breakdown": (
                    decision.score_breakdown.model_dump(mode="json")
                    if decision.score_breakdown
                    else None
                ),
                "conflict_type": (
                    decision.conflict_report.conflict_type.value
                    if decision.conflict_report
                    else None
                ),
            },
        )

    def all_events(self) -> list[ProvenanceEvent]:
        """Return all logged events in chronological order."""
        return list(self._events)

    def events_for_fact(self, fact_id: str) -> list[ProvenanceEvent]:
        """Return events directly involving fact_id as primary or target."""
        return [
            e
            for e in self._events
            if e.fact_id == fact_id or e.target_fact_id == fact_id
        ]

    def explain(self, fact_id: str, facts_by_id: dict[str, Fact]) -> dict[str, Any]:
        """Return a complete provenance explanation chain for a given fact_id."""
        fact = facts_by_id.get(fact_id)
        if fact is None:
            return {
                "fact_id": fact_id,
                "found": False,
                "summary": f"Fact '{fact_id}' not found in MemoryMesh.",
            }

        # Trace supersession ancestry chain
        supersedes_chain: list[dict[str, Any]] = []
        cursor = fact.supersedes
        visited: set[str] = {fact.id}
        while cursor and cursor not in visited and cursor in facts_by_id:
            visited.add(cursor)
            prev = facts_by_id[cursor]
            supersedes_chain.append(
                {
                    "fact_id": prev.id,
                    "object": prev.object,
                    "status": prev.status.value,
                    "source": f"{prev.source.name} ({prev.source.type.value})",
                    "valid_from": prev.valid_from.isoformat() if prev.valid_from else None,
                    "valid_to": prev.valid_to.isoformat() if prev.valid_to else None,
                }
            )
            cursor = prev.supersedes

        # Find contradicting/rejected/disputed facts on the same subject & predicate
        norm_subj = normalize_entity(fact.subject)
        contradictions: list[dict[str, Any]] = []
        for other in facts_by_id.values():
            if other.id == fact.id:
                continue
            if (
                normalize_entity(other.subject) == norm_subj
                and other.predicate == fact.predicate
                and other.status in {FactStatus.DISPUTED, FactStatus.REJECTED}
            ):
                contradictions.append(
                    {
                        "fact_id": other.id,
                        "object": other.object,
                        "status": other.status.value,
                        "source": f"{other.source.name} ({other.source.type.value})",
                        "confidence": other.confidence,
                    }
                )

        sources = [
            {
                "name": s.name,
                "type": s.type.value,
                "timestamp": s.timestamp.isoformat(),
            }
            for s in fact.corroborating_sources
        ]
        events = [e.model_dump(mode="json") for e in self.events_for_fact(fact_id)]

        src_desc = ", ".join(f"{s['name']} ({s['type']})" for s in sources)
        summary_parts = [
            f"Memory [{fact.status.value}]: {fact.subject} {fact.predicate} {fact.object} "
            f"(confidence={fact.confidence:.2f}, corroborations={fact.corroboration_count}).",
            f"Supported by: {src_desc}.",
        ]
        if supersedes_chain:
            prev_vals = " <- ".join(item["object"] for item in supersedes_chain)
            summary_parts.append(f"Superseded prior value(s): {prev_vals}.")
        if fact.superseded_by and fact.superseded_by in facts_by_id:
            succ = facts_by_id[fact.superseded_by]
            summary_parts.append(
                f"Later superseded by '{succ.object}' ({succ.source.name})."
            )
        if contradictions:
            c_desc = ", ".join(
                f"'{c['object']}' [{c['status']} from {c['source']}]"
                for c in contradictions
            )
            summary_parts.append(f"Competing/rejected claims: {c_desc}.")
        if fact.review_reason:
            summary_parts.append(f"Review note: {fact.review_reason}.")

        return {
            "fact_id": fact.id,
            "found": True,
            "subject": fact.subject,
            "predicate": fact.predicate,
            "object": fact.object,
            "status": fact.status.value,
            "confidence": fact.confidence,
            "corroboration_count": fact.corroboration_count,
            "context": dict(fact.context),
            "valid_from": fact.valid_from.isoformat() if fact.valid_from else None,
            "valid_to": fact.valid_to.isoformat() if fact.valid_to else None,
            "recorded_at": fact.recorded_at.isoformat(),
            "sources": sources,
            "supersedes_chain": supersedes_chain,
            "superseded_by": fact.superseded_by,
            "contradictions": contradictions,
            "events": events,
            "summary": " ".join(summary_parts),
        }

    def export_json(self) -> list[dict[str, Any]]:
        return [e.model_dump(mode="json") for e in self._events]

    @classmethod
    def from_json(cls, items: list[dict[str, Any]]) -> "ProvenanceLog":
        return cls([ProvenanceEvent.model_validate(item) for item in items])
