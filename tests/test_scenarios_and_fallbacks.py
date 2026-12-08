"""Tests for all demo scenarios and graceful fallbacks when optional packages are missing."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

from memorymesh import DecisionAction, FactStatus, MemoryMesh, NLIWrapper, SimilarityEngine, Source, SourceType

SCENARIOS_PATH = Path(__file__).resolve().parent.parent / "data" / "scenarios.json"


def test_server_a_demo_scenario_all_steps_and_queries():
    with SCENARIOS_PATH.open("r", encoding="utf-8") as fh:
        scenarios = {s["id"]: s for s in json.load(fh)["scenarios"]}
    sc = scenarios["server_a"]

    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    step_decisions = []
    for step in sc["steps"]:
        src = Source.model_validate(step["source"])
        decs = mem.add_text(step["text"], source=src, confidence=step["confidence"])
        assert len(decs) == 1
        dec = decs[0]
        assert dec.action.value == step["expected_action"], f"Step {step['step']} failed: {dec}"
        fact = mem.graph.get_fact(dec.fact_id)
        assert fact is not None
        assert fact.status.value == step["expected_status"]
        if step.get("expects_affected_review"):
            assert len(dec.affected_fact_ids) >= 1
        step_decisions.append(dec)

    # Check queries
    q_now = mem.query("What Python does Server A use now?")
    assert "3.13" in q_now.answer

    q_2025 = mem.query("What Python did Server A use in 2025?")
    assert "3.10" in q_2025.answer

    q_stg = mem.query("What Python does Server A use in staging?")
    assert "3.11" in q_stg.answer

    q_feb = mem.query(
        "What did we believe on 2026-02-01?",
        subject="Server A",
        predicate="uses_python_version",
        as_known_at="2026-02-01T00:00:00Z",
    )
    assert "3.10" in q_feb.answer

    # Explain top fact
    exp = mem.explain(q_now.facts[0].fact.id)
    assert len(exp["supersedes_chain"]) == 3  # 3.12.1 -> 3.12 -> 3.10
    assert len(exp["contradictions"]) >= 1  # rejected 3.9


def test_alice_career_demo_scenario():
    with SCENARIOS_PATH.open("r", encoding="utf-8") as fh:
        scenarios = {s["id"]: s for s in json.load(fh)["scenarios"]}
    sc = scenarios["alice_career"]

    mem = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    for step in sc["steps"]:
        src = Source.model_validate(step["source"])
        decs = mem.add_text(step["text"], source=src, confidence=step["confidence"])
        assert len(decs) == 1
        assert decs[0].action.value == step["expected_action"]

    assert "Globex" in mem.query(subject="Alice", predicate="works_at").answer
    assert "Berlin" in mem.query(subject="Alice", predicate="lives_in").answer
    assert "Acme" in mem.query(subject="Alice", predicate="works_at", as_of="2024-06-01T00:00:00Z").answer


def test_optional_models_missing_graceful_fallback(monkeypatch):
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name in {"sentence_transformers", "transformers", "anthropic", "openai"}:
            raise ImportError(f"Simulated missing optional module: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-for-fallback-test")

    sim = SimilarityEngine(use_embeddings=True)
    assert sim.embeddings_available is False
    assert sim.text_similarity("Server A uses Python", "Server A runs Python") > 0.3

    nli = NLIWrapper(enabled=True)
    assert nli.available is False
    assert nli.predict("a", "b").label == "unavailable"

    mem = MemoryMesh(use_embeddings=True, use_nli=True, use_llm=True)
    decs = mem.add_text("Server A uses Python 3.12", source="doc", source_type=SourceType.DOC)
    assert decs[0].action == DecisionAction.COEXIST
    assert mem.query("Server A Python").facts[0].fact.status == FactStatus.CURRENT
