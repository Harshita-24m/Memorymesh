"""Tests for schema models, TrustRegistry, PredicateRegistry, and MemoryGraph."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memorymesh.graph import MemoryGraph
from memorymesh.schema import Fact, FactStatus, Source, SourceType
from memorymesh.similarity import SimilarityEngine, normalize_entity
from memorymesh.trust import PredicateRegistry, TrustRegistry


def test_source_and_fact_utc_normalization():
    src = Source(name="doc1", type=SourceType.DOC, timestamp="2025-01-15T10:00:00")
    assert src.timestamp.tzinfo == timezone.utc
    fact = Fact(
        subject="Server A",
        predicate="uses_python_version",
        object="3.10",
        valid_from="2025-01-15",
        source=src,
    )
    assert fact.valid_from is not None
    assert fact.valid_from.tzinfo == timezone.utc
    assert fact.corroboration_count == 1


def test_fact_corroboration_deduplicates_same_source():
    src1 = Source(name="sys_a", type=SourceType.SYSTEM)
    src2 = Source(name="SYS_A", type=SourceType.SYSTEM)
    src3 = Source(name="doc_b", type=SourceType.DOC)
    fact = Fact(subject="Server A", predicate="status", object="active", source=src1)
    assert fact.add_corroboration(src2) is False
    assert fact.corroboration_count == 1
    assert fact.add_corroboration(src3) is True
    assert fact.corroboration_count == 2


def test_trust_registry_defaults_and_overrides():
    reg = TrustRegistry()
    doc_src = Source(name="runbook", type=SourceType.DOC)
    forum_src = Source(name="anon", type=SourceType.FORUM)
    assert reg.get_trust(doc_src) > reg.get_trust(forum_src)

    reg.set_source_trust("anon", 0.85)
    assert reg.get_trust(forum_src) == pytest.approx(0.85)
    reg.remove_source_override("anon")
    assert reg.get_trust(forum_src) == pytest.approx(0.25)


def test_trust_registry_roundtrip():
    reg = TrustRegistry(source_overrides={"vip_bot": 0.99})
    reg.set_type_trust(SourceType.SLACK, 0.82)
    restored = TrustRegistry.from_dict(reg.to_dict())
    assert restored.get_trust(Source(name="vip_bot", type=SourceType.USER)) == pytest.approx(0.99)
    assert restored.get_trust(Source(name="any", type=SourceType.SLACK)) == pytest.approx(0.82)


def test_predicate_registry_loads_yaml_and_aliases():
    preds = PredicateRegistry.default()
    assert preds.canonical_predicate("runs_python") == "uses_python_version"
    assert preds.get("uses_python_version").cardinality == "single"
    assert preds.get("knows_language").cardinality == "multi"
    assert "uses_package" in preds.dependents_of("uses_python_version")


def test_entity_normalization_and_distinct_ids():
    sim = SimilarityEngine(use_embeddings=False)
    assert normalize_entity("Server A") == "server a"
    assert normalize_entity("server-a") == "server a"
    assert normalize_entity("srv a") == "server a"
    assert sim.entities_match("Server A", "srv-a") is True
    assert sim.entities_match("Server A", "Server B") is False
    assert sim.entities_match("Server 1", "Server 10") is False
    assert sim.entities_match("Alice Vance", "Alice Vance #1") is False


def test_memory_graph_edges_and_pyvis_html():
    g = MemoryGraph()
    s = Source(name="doc", type=SourceType.DOC, timestamp="2024-01-01T00:00:00Z")
    f1 = Fact(subject="Server A", predicate="uses_python_version", object="3.10", valid_from=s.timestamp, source=s)
    f2 = Fact(subject="Server A", predicate="uses_python_version", object="3.12", valid_from="2026-03-01T00:00:00Z", source=s)
    f3 = Fact(subject="App X", predicate="depends_on", object="Server A", valid_from="2024-02-01T00:00:00Z", source=s)

    g.add_fact(f1)
    g.add_fact(f2)
    g.add_fact(f3)
    g.supersede(f1.id, f2.id)

    assert g.get_fact(f1.id).status == FactStatus.HISTORICAL
    assert g.get_fact(f2.id).supersedes == f1.id
    assert "App X" in g.dependents_of_entity("Server A")
    assert len(g.neighbors("Server A")) >= 3

    html = g.to_pyvis_html(as_of=datetime(2025, 1, 1, tzinfo=timezone.utc))
    assert "<html" in html.lower()
    assert "Server A" in html


def test_memory_graph_export_import_equality():
    g1 = MemoryGraph()
    s = Source(name="doc", type=SourceType.DOC, timestamp="2025-01-01T00:00:00Z")
    f1 = Fact(subject="Server A", predicate="has_port", object="8080", valid_from=s.timestamp, source=s)
    g1.add_fact(f1)
    exported = g1.export_json()

    g2 = MemoryGraph()
    g2.import_json(exported)
    assert len(g2.all_facts()) == 1
    assert g2.get_fact(f1.id).object == "8080"
