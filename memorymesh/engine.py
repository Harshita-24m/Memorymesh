"""MemoryMesh facade orchestrating extraction, conflict resolution, graph, temporal, and provenance."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from memorymesh.contradiction import ContradictionEngine
from memorymesh.decision import DecisionPolicy, PolicyWeights
from memorymesh.dependency import propagate_dependencies
from memorymesh.extractor import (
    BaselineRuleExtractor,
    HybridExtractor,
    LLMExtractor,
    RuleExtractor,
)
from memorymesh.graph import MemoryGraph
from memorymesh.nli import NLIWrapper
from memorymesh.provenance import ProvenanceLog
from memorymesh.retrieval import Retriever
from memorymesh.schema import (
    ConflictType,
    Decision,
    DecisionAction,
    Fact,
    FactStatus,
    RetrievalResult,
    Source,
    SourceType,
    ensure_utc,
    utc_now,
)
from memorymesh.similarity import SimilarityEngine
from memorymesh.temporal import (
    TimelineEntry,
    build_timeline,
    compute_backfill_valid_to,
)
from memorymesh.trust import PredicateRegistry, TrustRegistry


class _LoadMethod:
    """Descriptor allowing MemoryMesh.load(path) and instance.load(path)."""

    def __init__(self, func: Any) -> None:
        self.func = func

    def __get__(self, instance: Optional["MemoryMesh"], owner: type["MemoryMesh"]) -> Any:
        if instance is None:
            def _cls_load(path: str | Path) -> "MemoryMesh":
                mesh = owner()
                return self.func(mesh, path)

            return _cls_load

        def _inst_load(path: str | Path) -> "MemoryMesh":
            return self.func(instance, path)

        return _inst_load


class MemoryMesh:
    """Conflict-aware, bitemporal, provenance-tracked AI long-term memory."""

    def __init__(
        self,
        predicates_path: Optional[str | Path] = None,
        weights: Optional[PolicyWeights] = None,
        trust_registry: Optional[TrustRegistry] = None,
        use_embeddings: bool = True,
        use_nli: bool = True,
        use_llm: bool = True,
        extractor: Optional[Any] = None,
    ) -> None:
        self.predicates = (
            PredicateRegistry.from_yaml(predicates_path)
            if predicates_path
            else PredicateRegistry.default()
        )
        self.trust = trust_registry or TrustRegistry()
        self.weights = weights or PolicyWeights()

        self.similarity = SimilarityEngine(
            use_embeddings=use_embeddings, local_files_only=True
        )
        self.nli = NLIWrapper(enabled=use_nli, local_files_only=True)
        self.contradiction = ContradictionEngine(
            predicate_registry=self.predicates,
            similarity_engine=self.similarity,
            nli_wrapper=self.nli,
        )
        self.policy = DecisionPolicy(
            trust_registry=self.trust,
            weights=self.weights,
        )
        self.graph = MemoryGraph()
        self.provenance = ProvenanceLog()
        self.rule_extractor = RuleExtractor()
        self.hybrid_extractor = HybridExtractor(rule_extractor=self.rule_extractor)
        if extractor is not None:
            self.extractor: Any = extractor
        else:
            self.extractor = (
                LLMExtractor(fallback=self.hybrid_extractor)
                if use_llm
                else self.hybrid_extractor
            )
        self.retriever = Retriever(
            similarity=self.similarity, predicates=self.predicates
        )

    def _apply_decision(self, new_fact: Fact, decision: Decision) -> Decision:
        facts_by_id = {f.id: f for f in self.graph.all_facts()}
        target = facts_by_id.get(decision.target_fact_id) if decision.target_fact_id else None
        before_target = target.model_dump(mode="json") if target else None
        after_target: Optional[dict[str, Any]] = None

        if decision.action == DecisionAction.MERGE and target is not None:
            added_src = target.add_corroboration(new_fact.source)
            # Bounded confidence boost on independent corroboration
            if added_src:
                target.confidence = round(
                    min(0.99, target.confidence + 0.04 * (1.0 - target.confidence)), 4
                )
            self.graph.update_fact(target)
            after_target = target.model_dump(mode="json")
            self.provenance.record_decision(
                decision, new_fact, before_target=before_target, after_target=after_target
            )
            return decision

        if decision.action == DecisionAction.REJECT:
            new_fact.status = FactStatus.REJECTED
            new_fact.review_reason = decision.reason
            self.graph.add_fact(new_fact)
            if target is not None:
                self.graph.add_conflict_edge(target.id, new_fact.id, reason=decision.reason)
            self.provenance.record_decision(
                decision, new_fact, before_target=before_target
            )
            return decision

        if decision.action == DecisionAction.DISPUTE and target is not None:
            target.status = FactStatus.DISPUTED
            new_fact.status = FactStatus.DISPUTED
            self.graph.update_fact(target)
            self.graph.add_fact(new_fact)
            self.graph.add_conflict_edge(target.id, new_fact.id, reason=decision.reason)
            after_target = target.model_dump(mode="json")
            self.provenance.record_decision(
                decision, new_fact, before_target=before_target, after_target=after_target
            )
            return decision

        if decision.action in {DecisionAction.REPLACE, DecisionAction.MODIFY} and target is not None:
            valid_to = new_fact.valid_from or new_fact.source.timestamp
            new_fact.status = FactStatus.CURRENT
            self.graph.add_fact(new_fact)
            self.graph.supersede(target.id, new_fact.id, valid_to=valid_to)

            # Also resolve any other active/disputed facts in the exact same slot
            for other in self.graph.all_facts():
                if other.id in {target.id, new_fact.id}:
                    continue
                if other.status in {FactStatus.CURRENT, FactStatus.DISPUTED, FactStatus.NEEDS_REVIEW}:
                    if (
                        self.contradiction.canonicalize_predicate(other.predicate)
                        == self.contradiction.canonicalize_predicate(new_fact.predicate)
                        and self.similarity.entities_match(other.subject, new_fact.subject)
                        and self.contradiction.contexts_overlap(
                            other.context,
                            new_fact.context,
                            self.predicates.get(new_fact.predicate).context_keys,
                        )[0]
                    ):
                        self.graph.supersede(other.id, new_fact.id, valid_to=valid_to)

            after_target = target.model_dump(mode="json")
            self.provenance.record_decision(
                decision, new_fact, before_target=before_target, after_target=after_target
            )
            affected = propagate_dependencies(
                new_fact.id, self.graph, self.predicates, self.provenance
            )
            decision.affected_fact_ids = affected
            return decision

        # COEXIST (new fact, context-isolated fact, or backfilled history)
        if decision.details.get("backfill"):
            new_fact.status = FactStatus.HISTORICAL
            if new_fact.valid_to is None:
                inferred_end = compute_backfill_valid_to(
                    new_fact, self.graph.all_facts()
                )
                if inferred_end is not None:
                    new_fact.valid_to = inferred_end
        else:
            new_fact.status = FactStatus.CURRENT

        self.graph.add_fact(new_fact)
        self.provenance.record_decision(decision, new_fact, before_target=before_target)
        return decision

    def add_fact(self, fact: Fact) -> Decision:
        """Ingest a pre-built Fact object through contradiction & decision policy."""
        fact.predicate = self.contradiction.canonicalize_predicate(fact.predicate)
        existing = self.graph.all_facts()
        report = self.contradiction.detect(fact, existing)
        facts_by_id = {f.id: f for f in existing}
        decision = self.policy.decide(fact, report, facts_by_id)
        return self._apply_decision(fact, decision)

    def add(
        self,
        subject: str,
        predicate: str,
        object: str,
        source: Optional[Source | dict[str, Any] | str] = None,
        source_type: SourceType | str = SourceType.USER,
        valid_from: Optional[datetime | str] = None,
        valid_to: Optional[datetime | str] = None,
        recorded_at: Optional[datetime | str] = None,
        confidence: float = 0.85,
        context: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        raw_text: str = "",
        intent_historical: bool = False,
        intent_supersedes: bool = False,
    ) -> Decision:
        """Structured fact insertion without needing natural-language extraction."""
        ts = ensure_utc(self._parse_dt(valid_from)) if valid_from else None
        rec = ensure_utc(self._parse_dt(recorded_at)) if recorded_at else None

        if isinstance(source, Source):
            src_obj = source
        elif isinstance(source, dict):
            src_obj = Source.model_validate(source)
        else:
            src_name = str(source) if source else "direct_api"
            src_ts = ts or rec or utc_now()
            src_obj = Source(
                name=src_name, type=SourceType(source_type), timestamp=src_ts
            )

        fact = Fact(
            subject=subject,
            predicate=predicate,
            object=object,
            valid_from=ts or src_obj.timestamp,
            valid_to=ensure_utc(self._parse_dt(valid_to)) if valid_to else None,
            recorded_at=rec or src_obj.timestamp,
            confidence=confidence,
            context={k: str(v).lower() for k, v in (context or {}).items()},
            metadata=dict(metadata or {}),
            source=src_obj,
            raw_text=raw_text or f"{subject} {predicate} {object}",
            intent_historical=intent_historical,
            intent_supersedes=intent_supersedes,
        )
        return self.add_fact(fact)

    @staticmethod
    def _parse_dt(val: Optional[datetime | str]) -> Optional[datetime]:
        if val is None:
            return None
        if isinstance(val, datetime):
            return ensure_utc(val)
        from dateutil import parser as date_parser

        return ensure_utc(date_parser.parse(val))

    def add_text(
        self,
        text: str,
        source: Optional[Source | dict[str, Any] | str] = None,
        source_type: SourceType | str = SourceType.USER,
        timestamp: Optional[datetime | str] = None,
        recorded_at: Optional[datetime | str] = None,
        confidence: float = 0.85,
        reference_date: Optional[datetime | str] = None,
        context: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> list[Decision]:
        """Extract Facts from natural language text and ingest each through the policy."""
        parsed_ts = self._parse_dt(timestamp)
        parsed_rec = self._parse_dt(recorded_at)
        parsed_ref = self._parse_dt(reference_date)

        if isinstance(source, Source):
            src_obj = source
        elif isinstance(source, dict):
            src_obj = Source.model_validate(source)
        else:
            src_obj = Source(
                name=str(source) if source else "user_input",
                type=SourceType(source_type),
                timestamp=parsed_ts or parsed_rec or utc_now(),
            )

        extracted = self.extractor.extract(
            text,
            source=src_obj,
            confidence=confidence,
            reference_date=parsed_ref or src_obj.timestamp,
            extra_context=context,
        )
        decisions: list[Decision] = []
        for fact in extracted:
            if parsed_rec is not None:
                fact.recorded_at = parsed_rec
            if metadata:
                fact.metadata.update(metadata)
            decisions.append(self.add_fact(fact))
        return decisions

    def query(
        self,
        query_text: str = "",
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        as_of: Optional[datetime | str] = None,
        as_known_at: Optional[datetime | str] = None,
        context: Optional[dict[str, str]] = None,
        include_history: bool = False,
        include_disputed: bool = True,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Query MemoryMesh with temporal and context filtering."""
        return self.retriever.retrieve(
            self.graph.all_facts(),
            query_text=query_text,
            subject=subject,
            predicate=predicate,
            as_of=self._parse_dt(as_of),
            as_known_at=self._parse_dt(as_known_at),
            context=context,
            include_history=include_history,
            include_disputed=include_disputed,
            top_k=top_k,
        )

    def explain(self, fact_id: str) -> dict[str, Any]:
        """Return full provenance, supersession chain, and contradictions for fact_id."""
        facts_by_id = {f.id: f for f in self.graph.all_facts()}
        return self.provenance.explain(fact_id, facts_by_id)

    def timeline(
        self,
        subject: str,
        predicate: Optional[str] = None,
        context: Optional[dict[str, str]] = None,
        include_rejected: bool = False,
    ) -> list[TimelineEntry]:
        """Return ordered validity intervals for a subject (and optional predicate)."""
        canon_pred = (
            self.contradiction.canonicalize_predicate(predicate) if predicate else None
        )
        return build_timeline(
            self.graph.all_facts(),
            subject=subject,
            predicate=canon_pred,
            context=context,
            include_rejected=include_rejected,
        )

    def set_weights(
        self,
        recency: float,
        trust: float,
        confidence: float,
        corroboration: float,
    ) -> None:
        """Update policy scoring weights dynamically."""
        self.weights = PolicyWeights(
            recency=recency,
            trust=trust,
            confidence=confidence,
            corroboration=corroboration,
        )
        self.policy.weights = self.weights

    def save(self, path: str | Path) -> None:
        """Persist the complete MemoryMesh state to a single JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "graph": self.graph.export_json(),
            "provenance": self.provenance.export_json(),
            "trust": self.trust.to_dict(),
            "weights": self.weights.as_dict(),
        }
        with p.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)

    @_LoadMethod
    def load(self, path: str | Path) -> "MemoryMesh":
        """Load MemoryMesh state from a single JSON file."""
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        self.graph.import_json(payload.get("graph", {}))
        self.provenance = ProvenanceLog.from_json(payload.get("provenance", []))
        if "trust" in payload:
            self.trust = TrustRegistry.from_dict(payload["trust"])
            self.policy.trust = self.trust
        if "weights" in payload:
            w = payload["weights"]
            self.set_weights(
                recency=float(w.get("recency", 0.4)),
                trust=float(w.get("trust", 0.3)),
                confidence=float(w.get("confidence", 0.2)),
                corroboration=float(w.get("corroboration", 0.1)),
            )
        return self
