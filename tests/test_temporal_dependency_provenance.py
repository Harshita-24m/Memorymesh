"""Tests for bitemporal queries, timelines, backfill, dependency propagation, and provenance."""

from __future__ import annotations

from datetime import datetime, timezone

from memorymesh import DecisionAction, FactStatus, MemoryMesh, Source, SourceType
from memorymesh.temporal import TimelineEntry, detect_anomalies


def test_bitemporal_as_of_and_as_known_at():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    mem.add(
        "Server A", "uses_python_version", "3.10",
        source=Source(name="doc", type=SourceType.DOC, timestamp="2024-01-15T00:00:00Z"),
        valid_from="2024-01-15T00:00:00Z",
        recorded_at="2024-01-15T00:00:00Z",
    )
    mem.add(
        "Server A", "uses_python_version", "3.12",
        source=Source(name="slack", type=SourceType.SLACK, timestamp="2026-03-01T00:00:00Z"),
        valid_from="2026-03-01T00:00:00Z",
        recorded_at="2026-03-01T00:00:00Z",
        intent_supersedes=True,
    )

    cur = mem.query(subject="Server A", predicate="uses_python_version")
    assert cur.facts[0].fact.object == "3.12"

    in_2025 = mem.query(subject="Server A", predicate="uses_python_version", as_of="2025-06-01T00:00:00Z")
    assert len(in_2025.facts) == 1
    assert in_2025.facts[0].fact.object == "3.10"

    known_feb = mem.query(subject="Server A", predicate="uses_python_version", as_known_at="2026-02-01T00:00:00Z")
    assert len(known_feb.facts) == 1
    assert known_feb.facts[0].fact.object == "3.10"


def test_backfill_insertion_preserves_current():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    mem.add(
        "Alice", "works_at", "Globex",
        source=Source(name="hr", type=SourceType.DOC, timestamp="2025-06-01T00:00:00Z"),
        valid_from="2025-06-01T00:00:00Z",
    )
    dec = mem.add(
        "Alice", "works_at", "Acme",
        source=Source(name="archive", type=SourceType.DOC, timestamp="2022-01-01T00:00:00Z"),
        valid_from="2022-01-01T00:00:00Z",
        intent_historical=True,
    )
    assert dec.action == DecisionAction.COEXIST
    assert dec.details.get("backfill") is True

    cur = mem.query(subject="Alice", predicate="works_at")
    assert cur.facts[0].fact.object == "Globex"

    past = mem.query(subject="Alice", predicate="works_at", as_of="2023-06-01T00:00:00Z")
    assert past.facts[0].fact.object == "Acme"
    assert past.facts[0].fact.status == FactStatus.HISTORICAL
    assert past.facts[0].fact.valid_to == datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc)


def test_timeline_and_anomaly_detection():
    e1 = TimelineEntry(
        fact_id="1", subject="S", predicate="p", object="A",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        valid_to=datetime(2024, 6, 1, tzinfo=timezone.utc),
        recorded_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        status=FactStatus.HISTORICAL, source_name="d", source_type="doc", confidence=0.9, context={},
    )
    e2 = TimelineEntry(
        fact_id="2", subject="S", predicate="p", object="B",
        valid_from=datetime(2024, 8, 1, tzinfo=timezone.utc),
        valid_to=None,
        recorded_at=datetime(2024, 8, 1, tzinfo=timezone.utc),
        status=FactStatus.CURRENT, source_name="d", source_type="doc", confidence=0.9, context={},
    )
    anoms = detect_anomalies([e1, e2])
    assert len(anoms) == 1
    assert anoms[0].kind == "gap"

    e1_overlap = e1.model_copy(update={"valid_to": datetime(2024, 9, 1, tzinfo=timezone.utc)})
    anoms_ov = detect_anomalies([e1_overlap, e2])
    assert len(anoms_ov) == 1
    assert anoms_ov[0].kind == "overlap"


def test_dependency_propagation_and_provenance_explain():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    mem.add("Server A", "uses_python_version", "3.10", source="doc", source_type=SourceType.DOC, valid_from="2024-01-01")
    d_pkg = mem.add("Server A", "uses_package", "numpy 1.26", source="doc", source_type=SourceType.DOC, valid_from="2024-01-02")
    d_app = mem.add("App X", "depends_on", "Server A", source="doc", source_type=SourceType.DOC, valid_from="2024-01-03")

    d_upd = mem.add(
        "Server A", "uses_python_version", "3.12",
        source="sys", source_type=SourceType.SYSTEM, valid_from="2026-03-01", intent_supersedes=True
    )
    assert d_upd.action == DecisionAction.REPLACE
    assert d_pkg.fact_id in d_upd.affected_fact_ids
    assert d_app.fact_id in d_upd.affected_fact_ids
    assert mem.graph.get_fact(d_app.fact_id).status == FactStatus.NEEDS_REVIEW

    exp = mem.explain(d_upd.fact_id)
    assert exp["found"] is True
    assert exp["object"] == "3.12"
    assert len(exp["supersedes_chain"]) == 1
    assert exp["supersedes_chain"][0]["object"] == "3.10"
    assert "3.10" in exp["summary"]
