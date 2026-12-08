"""Bitemporal reasoning: valid-time, transaction-time, timelines, gaps & overlaps."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional

from pydantic import BaseModel

from memorymesh.schema import Fact, FactStatus, ensure_utc
from memorymesh.similarity import normalize_entity


class TimelineEntry(BaseModel):
    """Ordered temporal interval for a (subject, predicate) timeline."""

    fact_id: str
    subject: str
    predicate: str
    object: str
    valid_from: Optional[datetime]
    valid_to: Optional[datetime]
    recorded_at: datetime
    status: FactStatus
    source_name: str
    source_type: str
    confidence: float
    context: dict[str, str]


@dataclass
class TimelineAnomaly:
    """Detected gap or overlap between consecutive timeline intervals."""

    kind: str  # "gap" | "overlap"
    fact_a_id: str
    fact_b_id: str
    start: datetime
    end: datetime
    description: str


_PROVENANCE_CONTEXT_KEYS = frozenset(
    {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}
)


def _context_matches(
    fact_ctx: dict[str, str], query_ctx: Optional[dict[str, str]]
) -> bool:
    if not query_ctx:
        return True
    for k, v in query_ctx.items():
        if k in _PROVENANCE_CONTEXT_KEYS:
            continue
        fv = fact_ctx.get(k)
        if fv is not None and fv.lower() != v.lower():
            return False
        if fv is None and k == "env" and v.lower() != "prod":
            return False
    return True


def query_current(
    facts: Iterable[Fact],
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
    context: Optional[dict[str, str]] = None,
    include_disputed: bool = True,
) -> list[Fact]:
    """Return currently active facts."""
    allowed = {FactStatus.CURRENT, FactStatus.NEEDS_REVIEW}
    if include_disputed:
        allowed.add(FactStatus.DISPUTED)
    norm_s = normalize_entity(subject) if subject else None
    out: list[Fact] = []
    for f in facts:
        if f.status not in allowed:
            continue
        if norm_s and normalize_entity(f.subject) != norm_s:
            continue
        if predicate and f.predicate != predicate:
            continue
        if not _context_matches(f.context, context):
            continue
        out.append(f)
    return out


def query_as_of(
    facts: Iterable[Fact],
    as_of_date: datetime,
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
    context: Optional[dict[str, str]] = None,
) -> list[Fact]:
    """Return facts valid in real-world valid time at as_of_date."""
    ts = ensure_utc(as_of_date)
    assert ts is not None
    norm_s = normalize_entity(subject) if subject else None
    out: list[Fact] = []
    for f in facts:
        if f.status == FactStatus.REJECTED:
            continue
        if norm_s and normalize_entity(f.subject) != norm_s:
            continue
        if predicate and f.predicate != predicate:
            continue
        if not _context_matches(f.context, context):
            continue
        vf = ensure_utc(f.valid_from)
        vt = ensure_utc(f.valid_to)
        if vf is not None and vf > ts:
            continue
        if vt is not None and vt <= ts:
            continue
        out.append(f)
    return out


def query_as_known_at(
    facts: Iterable[Fact],
    known_at: datetime,
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
    context: Optional[dict[str, str]] = None,
) -> list[Fact]:
    """Return what the system believed to be current at transaction time known_at."""
    ts = ensure_utc(known_at)
    assert ts is not None
    norm_s = normalize_entity(subject) if subject else None

    fact_list = [f for f in facts if f.status != FactStatus.REJECTED]
    by_id = {f.id: f for f in fact_list}

    out: list[Fact] = []
    for f in fact_list:
        rec = ensure_utc(f.recorded_at)
        assert rec is not None
        if rec > ts:
            continue
        if norm_s and normalize_entity(f.subject) != norm_s:
            continue
        if predicate and f.predicate != predicate:
            continue
        if not _context_matches(f.context, context):
            continue

        # Was this fact already superseded by a fact recorded at or before known_at?
        superseded_by_then = False
        if f.superseded_by and f.superseded_by in by_id:
            succ = by_id[f.superseded_by]
            succ_rec = ensure_utc(succ.recorded_at)
            if succ_rec is not None and succ_rec <= ts:
                superseded_by_then = True

        if not superseded_by_then:
            out.append(f)
    return out


def build_timeline(
    facts: Iterable[Fact],
    subject: str,
    predicate: Optional[str] = None,
    context: Optional[dict[str, str]] = None,
    include_rejected: bool = False,
) -> list[TimelineEntry]:
    """Return ordered validity intervals for a subject (and optional predicate)."""
    norm_s = normalize_entity(subject)
    filtered: list[Fact] = []
    for f in facts:
        if not include_rejected and f.status == FactStatus.REJECTED:
            continue
        if normalize_entity(f.subject) != norm_s:
            continue
        if predicate and f.predicate != predicate:
            continue
        if not _context_matches(f.context, context):
            continue
        filtered.append(f)

    def _sort_key(f: Fact) -> tuple[float, float]:
        vf = ensure_utc(f.valid_from)
        rec = ensure_utc(f.recorded_at)
        return (
            vf.timestamp() if vf is not None else rec.timestamp(),  # type: ignore[union-attr]
            rec.timestamp(),  # type: ignore[union-attr]
        )

    filtered.sort(key=_sort_key)
    return [
        TimelineEntry(
            fact_id=f.id,
            subject=f.subject,
            predicate=f.predicate,
            object=f.object,
            valid_from=f.valid_from,
            valid_to=f.valid_to,
            recorded_at=f.recorded_at,
            status=f.status,
            source_name=f.source.name,
            source_type=f.source.type.value,
            confidence=f.confidence,
            context=dict(f.context),
        )
        for f in filtered
    ]


def detect_anomalies(entries: list[TimelineEntry]) -> list[TimelineAnomaly]:
    """Detect gaps or overlaps between consecutive timeline entries (same predicate & context)."""
    anomalies: list[TimelineAnomaly] = []
    grouped: dict[tuple[str, tuple[tuple[str, str], ...]], list[TimelineEntry]] = {}
    for e in entries:
        if e.status == FactStatus.REJECTED:
            continue
        ctx_key = tuple(sorted((k, v.lower()) for k, v in e.context.items()))
        grouped.setdefault((e.predicate, ctx_key), []).append(e)

    for _key, group in grouped.items():
        if len(group) < 2:
            continue
        for i in range(len(group) - 1):
            a = group[i]
            b = group[i + 1]
            a_end = ensure_utc(a.valid_to)
            b_start = ensure_utc(b.valid_from)
            if a_end is None and b_start is not None:
                # Open-ended earlier fact overlaps later fact
                anomalies.append(
                    TimelineAnomaly(
                        kind="overlap",
                        fact_a_id=a.fact_id,
                        fact_b_id=b.fact_id,
                        start=b_start,
                        end=b_start,
                        description=(
                            f"Open-ended '{a.object}' overlaps start of '{b.object}' at {b_start.isoformat()}"
                        ),
                    )
                )
            elif a_end is not None and b_start is not None:
                if a_end > b_start:
                    anomalies.append(
                        TimelineAnomaly(
                            kind="overlap",
                            fact_a_id=a.fact_id,
                            fact_b_id=b.fact_id,
                            start=b_start,
                            end=a_end,
                            description=(
                                f"Overlap between '{a.object}' (until {a_end.isoformat()}) "
                                f"and '{b.object}' (from {b_start.isoformat()})"
                            ),
                        )
                    )
                elif (b_start - a_end).total_seconds() > 1:
                    anomalies.append(
                        TimelineAnomaly(
                            kind="gap",
                            fact_a_id=a.fact_id,
                            fact_b_id=b.fact_id,
                            start=a_end,
                            end=b_start,
                            description=(
                                f"Gap between '{a.object}' (ended {a_end.isoformat()}) "
                                f"and '{b.object}' (started {b_start.isoformat()})"
                            ),
                        )
                    )
    return anomalies


def compute_backfill_valid_to(
    new_fact: Fact, existing_facts: Iterable[Fact]
) -> Optional[datetime]:
    """Find the earliest valid_from strictly after new_fact.valid_from in the same slot."""
    new_start = ensure_utc(new_fact.valid_from or new_fact.source.timestamp)
    if new_start is None:
        return None
    norm_s = normalize_entity(new_fact.subject)
    later_starts: list[datetime] = []
    for f in existing_facts:
        if f.status == FactStatus.REJECTED:
            continue
        if normalize_entity(f.subject) != norm_s or f.predicate != new_fact.predicate:
            continue
        if not _context_matches(f.context, new_fact.context):
            continue
        f_start = ensure_utc(f.valid_from or f.source.timestamp)
        if f_start is not None and f_start > new_start:
            later_starts.append(f_start)
    return min(later_starts) if later_starts else None
