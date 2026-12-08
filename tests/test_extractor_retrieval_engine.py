"""Tests for RuleExtractor, LLMExtractor fallback, Retriever, and Engine persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from memorymesh import DecisionAction, FactStatus, LLMExtractor, MemoryMesh, NaiveRAG, RuleExtractor, Source, SourceType


def test_rule_extractor_core_patterns():
    ext = RuleExtractor()
    src = Source(name="test", type=SourceType.SLACK, timestamp="2026-03-10T00:00:00Z")

    f1 = ext.extract("Server A uses Python 3.10", src)[0]
    assert (f1.subject, f1.predicate, f1.object) == ("Server A", "uses_python_version", "3.10")

    f2 = ext.extract("Server A migrated to Python 3.12", src)[0]
    assert f2.predicate == "uses_python_version"
    assert f2.object == "3.12"
    assert f2.intent_supersedes is True

    f3 = ext.extract("Staging Server A runs Python 3.11", src)[0]
    assert f3.subject == "Server A"
    assert f3.context == {"env": "staging"}
    assert f3.object == "3.11"

    f4 = ext.extract("Alice now works at Acme", src)[0]
    assert (f4.subject, f4.predicate, f4.object) == ("Alice", "works_at", "Acme")
    assert f4.intent_supersedes is True

    f5 = ext.extract("Alice moved to Berlin", src)[0]
    assert (f5.subject, f5.predicate, f5.object) == ("Alice", "lives_in", "Berlin")

    f6 = ext.extract("Python 3.12.1 is installed on Server A", src)[0]
    assert (f6.subject, f6.predicate, f6.object) == ("Server A", "uses_python_version", "3.12.1")


def test_rule_extractor_dates_and_relative_dates():
    ext = RuleExtractor()
    ref = datetime(2026, 6, 15, tzinfo=timezone.utc)
    src = Source(name="doc", type=SourceType.DOC, timestamp=ref)

    f1 = ext.extract("Server A migrated to Python 3.12 in March 2026", src, reference_date=ref)[0]
    assert f1.object == "3.12"
    assert f1.valid_from == datetime(2026, 3, 1, tzinfo=timezone.utc)

    f2 = ext.extract("Server A uses Python 3.10 since 2024-01", src, reference_date=ref)[0]
    assert f2.valid_from == datetime(2024, 1, 1, tzinfo=timezone.utc)

    f3 = ext.extract("Alice moved to Berlin last year", src, reference_date=ref)[0]
    assert f3.object == "Berlin"
    assert f3.valid_from.year == 2025

    f4 = ext.extract("Server A used to run Python 3.8", src, reference_date=ref)[0]
    assert f4.intent_historical is True
    assert f4.object == "3.8"


def test_retrieval_context_filtering_and_excludes_rejected():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    mem.add_text("Server A uses Python 3.12", source="doc", source_type=SourceType.DOC, timestamp="2026-01-01")
    mem.add_text("Staging Server A runs Python 3.11", source="email", source_type=SourceType.EMAIL, timestamp="2026-02-01")
    mem.add_text("Server A uses Python 3.9", source="forum_spam", source_type=SourceType.FORUM, timestamp="2026-03-01", confidence=0.3)

    res_prod = mem.query("What Python does Server A use now?")
    assert res_prod.facts[0].fact.object == "3.12"
    assert all(it.fact.context.get("env", "prod") == "prod" for it in res_prod.facts)
    assert all(it.fact.status != FactStatus.REJECTED for it in res_prod.facts)

    res_stg = mem.query("What Python does Server A use in staging?")
    assert len(res_stg.facts) == 1
    assert res_stg.facts[0].fact.object == "3.11"


def test_duplicate_corroboration_bumps_confidence():
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    d1 = mem.add("Server A", "uses_python_version", "3.12.1", source="sys1", source_type=SourceType.SYSTEM, confidence=0.85, valid_from="2026-04-01")
    d2 = mem.add("Server A", "uses_python_version", "3.12.1", source="sys2", source_type=SourceType.SYSTEM, confidence=0.90, valid_from="2026-04-02")
    assert d2.action == DecisionAction.MERGE
    f = mem.graph.get_fact(d1.fact_id)
    assert f.corroboration_count == 2
    assert f.confidence > 0.85


def test_persistence_save_and_load_roundtrip(tmp_path: Path):
    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    mem.trust.set_source_trust("custom_bot", 0.91)
    mem.set_weights(0.5, 0.25, 0.15, 0.1)
    d1 = mem.add_text("Server A uses Python 3.10", source="doc", source_type=SourceType.DOC, timestamp="2024-01-01")[0]
    d2 = mem.add_text("Server A migrated to Python 3.12", source="slack", source_type=SourceType.SLACK, timestamp="2026-03-01")[0]

    save_path = tmp_path / "memory_state.json"
    mem.save(save_path)

    loaded = MemoryMesh.load(save_path)
    assert len(loaded.graph.all_facts()) == len(mem.graph.all_facts())
    assert len(loaded.provenance.all_events()) == len(mem.provenance.all_events())
    assert loaded.trust.get_trust(Source(name="custom_bot", type=SourceType.USER)) == 0.91
    assert loaded.weights.recency == 0.5
    assert loaded.explain(d2.fact_id)["supersedes_chain"][0]["fact_id"] == d1.fact_id


def test_llm_extractor_graceful_fallback(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ext = LLMExtractor()
    assert ext.available is False
    facts = ext.extract("Server A uses Python 3.12", Source(name="u", type=SourceType.USER))
    assert len(facts) == 1
    assert facts[0].object == "3.12"


def test_naive_rag_baseline_is_append_only():
    rag = NaiveRAG()
    rag.add("Server A", "uses_python_version", "3.10", text="Server A uses Python 3.10")
    rag.add("Server A", "uses_python_version", "3.12", text="Server A migrated to Python 3.12")
    assert len(rag.chunks) == 2
    hits = rag.query("Server A Python", top_k=2)
    assert len(hits) == 2
