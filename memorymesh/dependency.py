"""Dependency propagation: flags dependent facts as NEEDS_REVIEW on change."""

from __future__ import annotations

from memorymesh.graph import MemoryGraph
from memorymesh.provenance import ProvenanceLog
from memorymesh.schema import FactStatus
from memorymesh.similarity import normalize_entity
from memorymesh.trust import PredicateRegistry


def propagate_dependencies(
    changed_fact_id: str,
    graph: MemoryGraph,
    predicates: PredicateRegistry,
    provenance: ProvenanceLog,
) -> list[str]:
    """Flag dependent facts as NEEDS_REVIEW when a fact changes via REPLACE or MODIFY.

    Checks two dependency paths:
    1. Entity dependencies: entities E with `E depends_on changed.subject` -> active facts
       of E are flagged NEEDS_REVIEW.
    2. Predicate dependencies: predicates configured under `dependents` of
       `changed.predicate` for the same subject -> flagged NEEDS_REVIEW.

    Returns the list of fact IDs newly marked NEEDS_REVIEW.
    """
    changed = graph.get_fact(changed_fact_id)
    if changed is None:
        return []

    affected_ids: list[str] = []
    norm_changed_subj = normalize_entity(changed.subject)
    dependent_predicates = set(predicates.dependents_of(changed.predicate))
    dependent_entities = {
        normalize_entity(ent) for ent in graph.dependents_of_entity(changed.subject)
    }

    for fact in graph.all_facts():
        if fact.id == changed.id:
            continue
        if fact.status not in {FactStatus.CURRENT}:
            continue

        fact_subj_norm = normalize_entity(fact.subject)
        trigger_reason: str | None = None

        # Same-subject dependent predicate (e.g., uses_python_version -> uses_package)
        if fact_subj_norm == norm_changed_subj and fact.predicate in dependent_predicates:
            if fact.predicate == "depends_on" and normalize_entity(fact.object) == norm_changed_subj:
                pass
            else:
                trigger_reason = (
                    f"Dependent predicate '{fact.predicate}' triggered by change to "
                    f"{changed.subject}.{changed.predicate} -> '{changed.object}'."
                )

        # Dependent entity (e.g., "App X depends_on Server A")
        if fact_subj_norm in dependent_entities:
            # Flag active dependency fact or active runtime facts of the dependent entity
            if fact.predicate == "depends_on" and normalize_entity(fact.object) == norm_changed_subj:
                trigger_reason = (
                    f"Upstream dependency '{changed.subject}' changed "
                    f"'{changed.predicate}' to '{changed.object}'."
                )
            elif fact.predicate in dependent_predicates | {"status", "uses_python_version", "uses_package"}:
                trigger_reason = (
                    f"Upstream entity '{changed.subject}' changed "
                    f"'{changed.predicate}' to '{changed.object}'."
                )

        if trigger_reason:
            before = fact.model_dump(mode="json")
            fact.status = FactStatus.NEEDS_REVIEW
            fact.review_reason = trigger_reason
            graph.update_fact(fact)
            provenance.record(
                action="NEEDS_REVIEW",
                fact_id=fact.id,
                target_fact_id=changed.id,
                actor=changed.source.name,
                source_type=changed.source.type.value,
                before_state=before,
                after_state=fact.model_dump(mode="json"),
                reason=trigger_reason,
            )
            affected_ids.append(fact.id)

    return affected_ids
