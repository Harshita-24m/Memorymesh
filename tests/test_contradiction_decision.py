"""Tests for 3-layer ContradictionEngine and DecisionPolicy."""

from __future__ import annotations

from memorymesh.contradiction import ContradictionEngine
from memorymesh.decision import DecisionPolicy
from memorymesh.nli import NLIResult
from memorymesh.schema import ConflictType, DecisionAction, Fact, Source, SourceType


def _fact(
    subj: str,
    pred: str,
    obj: str,
    ts: str = "2025-01-01T00:00:00Z",
    src_name: str = "doc1",
    src_type: SourceType = SourceType.DOC,
    conf: float = 0.88,
    ctx: dict[str, str] | None = None,
    intent_sup: bool = False,
    intent_hist: bool = False,
) -> Fact:
    return Fact(
        subject=subj,
        predicate=pred,
        object=obj,
        valid_from=ts,
        recorded_at=ts,
        confidence=conf,
        context=ctx or {},
        source=Source(name=src_name, type=src_type, timestamp=ts),
        raw_text=f"{subj} {pred} {obj}",
        intent_supersedes=intent_sup,
        intent_historical=intent_hist,
    )


def test_rule_layer_direct_and_multi_cardinality():
    ce = ContradictionEngine()
    f1 = _fact("Server A", "uses_python_version", "3.10")
    f2 = _fact("Server A", "uses_python_version", "3.12", ts="2026-01-01T00:00:00Z")
    rep = ce.detect(f2, [f1])
    assert rep.conflict_type == ConflictType.DIRECT

    k1 = _fact("Alice", "knows_language", "Python")
    k2 = _fact("Alice", "knows_language", "Rust")
    rep_k = ce.detect(k2, [k1])
    assert rep_k.conflict_type == ConflictType.NONE


def test_rule_layer_context_isolation():
    ce = ContradictionEngine()
    f_prod = _fact("Server A", "uses_python_version", "3.12", ctx={"env": "prod"})
    f_stg = _fact("Server A", "uses_python_version", "3.11", ctx={"env": "staging"})
    rep = ce.detect(f_stg, [f_prod])
    assert rep.conflict_type == ConflictType.CONTEXTUAL


def test_refinement_detection_version_and_hierarchy():
    ce = ContradictionEngine()
    f1 = _fact("Server A", "uses_python_version", "3.12")
    f2 = _fact("Server A", "uses_python_version", "3.12.1", ts="2025-02-01T00:00:00Z")
    assert ce.detect(f2, [f1]).conflict_type == ConflictType.REFINEMENT

    r1 = _fact("Edge-1", "hosted_in_region", "us-east")
    r2 = _fact("Edge-1", "hosted_in_region", "us-east-1", ts="2025-02-01T00:00:00Z")
    assert ce.detect(r2, [r1]).conflict_type == ConflictType.REFINEMENT


def test_similarity_layer_catches_entity_aliases_and_paraphrases():
    ce = ContradictionEngine()
    f1 = _fact("Server A", "uses_python_version", "3.10")
    f2 = _fact("srv-a", "uses_python_version", "3.12", ts="2026-01-01T00:00:00Z")
    rep = ce.detect(f2, [f1])
    assert rep.conflict_type == ConflictType.DIRECT

    d1 = _fact("CoreDB", "uses_database", "PostgreSQL")
    d2 = _fact("CoreDB", "uses_database", "Postgres", src_name="sys1")
    assert ce.detect(d2, [d1]).conflict_type == ConflictType.DUPLICATE


def test_nli_layer_boost_when_monkeypatched():
    ce = ContradictionEngine()
    # Simulate an available NLI cross-encoder via monkeypatching
    ce.nli.available = True
    ce.nli.predict = lambda p, h: NLIResult(
        label="contradiction",
        scores={"contradiction": 0.92, "entailment": 0.03, "neutral": 0.05},
        available=True,
    )
    f1 = _fact("Server A", "uses_python_version", "3.10")
    f2 = _fact("Server A", "uses_python_version", "3.12", ts="2026-01-01T00:00:00Z")
    rep = ce.detect(f2, [f1])
    assert rep.layer_scores["nli"] > 0.1
    assert rep.conflict_type == ConflictType.DIRECT


def test_decision_policy_all_actions():
    ce = ContradictionEngine()
    policy = DecisionPolicy()

    f_base = _fact("Server A", "uses_python_version", "3.10", ts="2024-01-01T00:00:00Z", conf=0.90)
    # 1. NONE -> COEXIST
    d_new = policy.decide(f_base, ce.detect(f_base, []), {})
    assert d_new.action == DecisionAction.COEXIST

    # 2. REPLACE
    f_up = _fact("Server A", "uses_python_version", "3.12", ts="2026-03-01T00:00:00Z", src_type=SourceType.SLACK, intent_sup=True)
    d_rep = policy.decide(f_up, ce.detect(f_up, [f_base]), {f_base.id: f_base})
    assert d_rep.action == DecisionAction.REPLACE
    assert d_rep.score_breakdown is not None

    # 3. MODIFY
    f_ref = _fact("Server A", "uses_python_version", "3.12.1", ts="2026-04-01T00:00:00Z", src_type=SourceType.SYSTEM)
    d_mod = policy.decide(f_ref, ce.detect(f_ref, [f_up]), {f_up.id: f_up})
    assert d_mod.action == DecisionAction.MODIFY

    # 4. REJECT low trust
    f_bad = _fact("Server A", "uses_python_version", "3.9", ts="2026-04-05T00:00:00Z", src_name="anon_forum", src_type=SourceType.FORUM, conf=0.40)
    d_rej = policy.decide(f_bad, ce.detect(f_bad, [f_ref]), {f_ref.id: f_ref})
    assert d_rej.action == DecisionAction.REJECT

    # 5. MERGE duplicate
    f_dup = _fact("Server A", "uses_python_version", "3.12.1", ts="2026-04-06T00:00:00Z", src_name="telemetry", src_type=SourceType.SYSTEM)
    d_mrg = policy.decide(f_dup, ce.detect(f_dup, [f_ref]), {f_ref.id: f_ref})
    assert d_mrg.action == DecisionAction.MERGE

    # 6. DISPUTE equal trust same date
    d_a = _fact("Server A", "uses_database", "PostgreSQL 15", ts="2026-04-10T10:00:00Z", src_name="ops", src_type=SourceType.SLACK, conf=0.85)
    d_b = _fact("Server A", "uses_database", "MySQL 8.0", ts="2026-04-10T11:00:00Z", src_name="dev", src_type=SourceType.SLACK, conf=0.85)
    d_dis = policy.decide(d_b, ce.detect(d_b, [d_a]), {d_a.id: d_a})
    assert d_dis.action == DecisionAction.DISPUTE

    # 7. COEXIST contextual
    f_stg = _fact("Server A", "uses_python_version", "3.11", ts="2026-04-12T00:00:00Z", ctx={"env": "staging"})
    d_ctx = policy.decide(f_stg, ce.detect(f_stg, [f_ref]), {f_ref.id: f_ref})
    assert d_ctx.action == DecisionAction.COEXIST
