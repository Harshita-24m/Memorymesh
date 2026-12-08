"""Additional parametrized tests covering all predicates, extractors, edge cases, and eval."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from eval.public_benchmark import run_public_benchmarks
from eval.run_benchmark import evaluate_conflict_cases
from eval.wikidata_stream import evaluate_wikidata_stream
from memorymesh import (
    ConflictType,
    DecisionAction,
    FactStatus,
    LLMExtractor,
    MemoryMesh,
    PolicyWeights,
    RuleExtractor,
    SimilarityEngine,
    Source,
    SourceType,
)
from memorymesh.graph import MemoryGraph
from memorymesh.provenance import ProvenanceLog
from memorymesh.schema import Fact


@pytest.mark.parametrize(
    ("sentence", "expected_subj", "expected_pred", "expected_obj"),
    [
        ("Server A uses PostgreSQL 15", "Server A", "uses_database", "PostgreSQL 15"),
        ("Server A runs Ubuntu 22.04", "Server A", "runs_on_os", "Ubuntu 22.04"),
        ("Server A is hosted in us-east-1", "Server A", "hosted_in_region", "us-east-1"),
        ("Server A listens on port 8080", "Server A", "has_port", "8080"),
        ("Server A is owned by Platform Team", "Server A", "owned_by", "Platform Team"),
        ("App X depends on Server A", "App X", "depends_on", "Server A"),
        ("Server A status is healthy", "Server A", "status", "healthy"),
        ("Server A is deprecated", "Server A", "status", "deprecated"),
        ("Alice knows Python", "Alice", "knows_language", "Python"),
        ("pip package fastapi installed on Server A", "Server A", "uses_package", "fastapi"),
    ],
)
def test_rule_extractor_all_predicates(sentence, expected_subj, expected_pred, expected_obj):
    ext = RuleExtractor()
    src = Source(name="doc", type=SourceType.DOC, timestamp="2026-01-01T00:00:00Z")
    facts = ext.extract(sentence, src)
    assert len(facts) == 1
    assert facts[0].subject == expected_subj
    assert facts[0].predicate == expected_pred
    assert facts[0].object == expected_obj


def test_rule_extractor_multi_sentence_and_relative_months():
    ext = RuleExtractor()
    ref = datetime(2026, 6, 1, tzinfo=timezone.utc)
    src = Source(name="email", type=SourceType.EMAIL, timestamp=ref)
    facts = ext.extract(
        "Alice works at Acme; Alice moved to Berlin 2 months ago",
        src,
        reference_date=ref,
    )
    assert len(facts) == 2
    assert facts[0].predicate == "works_at"
    assert facts[1].predicate == "lives_in"
    assert facts[1].valid_from == datetime(2026, 4, 1, tzinfo=timezone.utc)


def test_source_trust_hierarchy():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    t_sys = mem.trust.get_trust(Source(name="s", type=SourceType.SYSTEM))
    t_doc = mem.trust.get_trust(Source(name="d", type=SourceType.DOC))
    t_email = mem.trust.get_trust(Source(name="e", type=SourceType.EMAIL))
    t_slack = mem.trust.get_trust(Source(name="sl", type=SourceType.SLACK))
    t_user = mem.trust.get_trust(Source(name="u", type=SourceType.USER))
    t_forum = mem.trust.get_trust(Source(name="f", type=SourceType.FORUM))
    assert t_sys >= t_doc >= t_email >= t_slack >= t_user > t_forum


def test_custom_weights_override_policy_decision():
    mem = MemoryMesh(
        weights=PolicyWeights(recency=0.0, trust=0.8, confidence=0.2, corroboration=0.0),
        use_embeddings=False,
        use_nli=False,
        use_llm=False,
    )
    mem.add(
        "Server A", "uses_python_version", "3.10",
        source="doc", source_type=SourceType.DOC, valid_from="2024-01-01"
    )
    # Even much newer user post has lower trust (0.70 < 0.90) when recency weight = 0
    dec = mem.add(
        "Server A", "uses_python_version", "3.12",
        source="user1", source_type=SourceType.USER, valid_from="2026-06-01", confidence=0.50
    )
    assert dec.action == DecisionAction.REJECT


def test_dispute_resolved_by_authoritative_source():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    d1 = mem.add("Server A", "uses_database", "PostgreSQL 15", source="team_a", source_type=SourceType.SLACK, valid_from="2026-04-10T10:00:00Z")
    d2 = mem.add("Server A", "uses_database", "MySQL 8.0", source="team_b", source_type=SourceType.SLACK, valid_from="2026-04-10T11:00:00Z")
    assert d2.action == DecisionAction.DISPUTE
    assert mem.graph.get_fact(d1.fact_id).status == FactStatus.DISPUTED

    d3 = mem.add(
        "Server A", "uses_database", "PostgreSQL 15",
        source="prod_telemetry", source_type=SourceType.SYSTEM,
        valid_from="2026-04-11T09:00:00Z", confidence=0.96, intent_supersedes=True
    )
    # Wait: PostgreSQL 15 matches d1 as duplicate or resolves dispute; if a new value arrives it replaces both
    assert d3.action in {DecisionAction.MERGE, DecisionAction.REPLACE}

    d4 = mem.add(
        "Server A", "uses_database", "PostgreSQL 16",
        source="prod_telemetry", source_type=SourceType.SYSTEM,
        valid_from="2026-04-12T09:00:00Z", confidence=0.96, intent_supersedes=True
    )
    assert d4.action == DecisionAction.REPLACE
    assert mem.graph.get_fact(d1.fact_id).status == FactStatus.HISTORICAL
    assert mem.graph.get_fact(d2.fact_id).status == FactStatus.HISTORICAL
    assert mem.graph.get_fact(d4.fact_id).status == FactStatus.CURRENT


def test_provenance_explain_missing_fact():
    log = ProvenanceLog()
    res = log.explain("missing-id", {})
    assert res["found"] is False


def test_similarity_empty_and_ranking():
    sim = SimilarityEngine(use_embeddings=False)
    assert sim.entity_similarity("", "Server A") == 0.0
    assert sim.text_similarity("", "hello") == 0.0
    ranked = sim.rank_texts("python version", ["database postgres", "python 3.12 version"])
    assert ranked[0][0] == 1


def test_memory_graph_get_as_of_and_conflict_edge():
    g = MemoryGraph()
    s = Source(name="d", type=SourceType.DOC, timestamp="2025-01-01")
    f1 = Fact(subject="S", predicate="status", object="a", valid_from="2025-01-01", valid_to="2025-06-01", status=FactStatus.HISTORICAL, source=s)
    f2 = Fact(subject="S", predicate="status", object="b", valid_from="2025-06-01", status=FactStatus.CURRENT, source=s)
    g.add_fact(f1)
    g.add_fact(f2)
    g.add_conflict_edge(f1.id, f2.id, reason="test")
    assert g.get_as_of("S", "status", datetime(2025, 3, 1, tzinfo=timezone.utc))[0].object == "a"
    assert g.get_current("S", "status")[0].object == "b"


def test_llm_extractor_malformed_response_falls_back(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    ext = LLMExtractor()
    assert ext.available is True
    # Since no real network / invalid key, fallback to RuleExtractor must succeed cleanly
    facts = ext.extract("Server A uses Python 3.12", Source(name="u", type=SourceType.USER))
    assert len(facts) == 1
    assert facts[0].object == "3.12"


def test_curated_benchmark_exceeds_90_percent_accuracy():
    bench_path = Path(__file__).resolve().parent.parent / "data" / "benchmark.json"
    with bench_path.open("r", encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    assert len(cases) >= 60
    res = evaluate_conflict_cases(cases, "curated_test")
    assert res["memorymesh"]["decision_accuracy"] >= 0.90
    assert res["memorymesh"]["decision_accuracy"] > res["naive_rag"]["decision_accuracy"]


def test_wikidata_stream_accuracy_and_public_skip(tmp_path: Path):
    w_res = evaluate_wikidata_stream()
    assert w_res["rows_streamed"] >= 300
    assert w_res["memorymesh_current_accuracy"] >= 0.90
    assert w_res["memorymesh_as_of_accuracy"] >= 0.90

    pub_res = run_public_benchmarks(external_dir=tmp_path / "nonexistent")
    assert pub_res["skipped"] is True
