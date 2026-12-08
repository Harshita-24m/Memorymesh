"""Decision policy and multi-factor scoring for conflict resolution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from memorymesh.schema import (
    ConflictReport,
    ConflictType,
    Decision,
    DecisionAction,
    Fact,
    FactStatus,
    ScoreBreakdown,
    ensure_utc,
)
from memorymesh.trust import TrustRegistry


@dataclass
class PolicyWeights:
    """Configurable weights for the decision policy score."""

    recency: float = 0.4
    trust: float = 0.3
    confidence: float = 0.2
    corroboration: float = 0.1

    def as_dict(self) -> dict[str, float]:
        return {
            "recency": self.recency,
            "trust": self.trust,
            "confidence": self.confidence,
            "corroboration": self.corroboration,
        }


class DecisionPolicy:
    """Evaluates a ConflictReport and computes the resolution Decision."""

    def __init__(
        self,
        trust_registry: Optional[TrustRegistry] = None,
        weights: Optional[PolicyWeights] = None,
        dispute_margin: float = 0.06,
        reject_margin: float = 0.08,
        min_override_trust: float = 0.35,
        recency_scale_days: float = 30.0,
    ) -> None:
        self.trust = trust_registry or TrustRegistry()
        self.weights = weights or PolicyWeights()
        self.dispute_margin = dispute_margin
        self.reject_margin = reject_margin
        self.min_override_trust = min_override_trust
        self.recency_scale_days = recency_scale_days

    @staticmethod
    def _effective_time(fact: Fact) -> datetime:
        dt = fact.valid_from or fact.source.timestamp or fact.recorded_at
        normalized = ensure_utc(dt)
        assert normalized is not None
        return normalized

    def score_pair(self, new_fact: Fact, old_fact: Fact) -> ScoreBreakdown:
        """Compute recency, trust, confidence, and corroboration scores."""
        t_new = self._effective_time(new_fact)
        t_old = self._effective_time(old_fact)
        delta_days = (t_new - t_old).total_seconds() / 86400.0

        rec_new = 0.5 + 0.5 * math.tanh(delta_days / self.recency_scale_days)
        rec_old = 1.0 - rec_new

        trust_new = self.trust.get_trust(new_fact.source)
        trust_old = self.trust.get_trust(old_fact.source)

        conf_new = float(new_fact.confidence)
        conf_old = float(old_fact.confidence)

        corr_new = min(1.0, new_fact.corroboration_count / 5.0)
        corr_old = min(1.0, old_fact.corroboration_count / 5.0)

        w = self.weights
        total_new = (
            w.recency * rec_new
            + w.trust * trust_new
            + w.confidence * conf_new
            + w.corroboration * corr_new
        )
        total_old = (
            w.recency * rec_old
            + w.trust * trust_old
            + w.confidence * conf_old
            + w.corroboration * corr_old
        )

        return ScoreBreakdown(
            recency_new=round(rec_new, 4),
            recency_old=round(rec_old, 4),
            trust_new=round(trust_new, 4),
            trust_old=round(trust_old, 4),
            confidence_new=round(conf_new, 4),
            confidence_old=round(conf_old, 4),
            corroboration_new=round(corr_new, 4),
            corroboration_old=round(corr_old, 4),
            total_new=round(total_new, 4),
            total_old=round(total_old, 4),
            weights=w.as_dict(),
        )

    def decide(
        self,
        new_fact: Fact,
        report: ConflictReport,
        existing_facts_by_id: dict[str, Fact],
    ) -> Decision:
        """Choose REPLACE, MODIFY, COEXIST, REJECT, DISPUTE, or MERGE."""
        if report.conflict_type == ConflictType.NONE or not report.matched_fact_id:
            if new_fact.intent_historical and not new_fact.intent_supersedes:
                return Decision(
                    action=DecisionAction.COEXIST,
                    fact_id=new_fact.id,
                    reason="Historical fact recorded with no active conflict.",
                    conflict_report=report,
                    details={"backfill": True},
                )
            return Decision(
                action=DecisionAction.COEXIST,
                fact_id=new_fact.id,
                reason="No conflicting facts found; stored as current memory.",
                conflict_report=report,
            )

        target = existing_facts_by_id.get(report.matched_fact_id)
        if target is None:
            return Decision(
                action=DecisionAction.COEXIST,
                fact_id=new_fact.id,
                reason="Matched target not found; stored as current memory.",
                conflict_report=report,
            )

        if report.conflict_type == ConflictType.CONTEXTUAL:
            return Decision(
                action=DecisionAction.COEXIST,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                reason=(
                    f"Context isolation allows '{new_fact.object}' to coexist with "
                    f"'{target.object}' (contexts: {new_fact.context} vs {target.context})."
                ),
                conflict_report=report,
            )

        if report.conflict_type == ConflictType.DUPLICATE:
            breakdown = self.score_pair(new_fact, target)
            return Decision(
                action=DecisionAction.MERGE,
                fact_id=target.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Duplicate value '{target.object}' corroborated by source "
                    f"'{new_fact.source.name}' ({new_fact.source.type.value})."
                ),
                conflict_report=report,
            )

        breakdown = self.score_pair(new_fact, target)
        t_new = self._effective_time(new_fact)
        t_old = self._effective_time(target)
        delta_days = (t_new - t_old).total_seconds() / 86400.0
        diff = breakdown.total_new - breakdown.total_old

        # Low-trust uncorroborated source cannot override an established trusted source
        if (
            breakdown.trust_new < self.min_override_trust
            and (breakdown.trust_old - breakdown.trust_new) >= 0.35
            and new_fact.corroboration_count == 1
        ):
            return Decision(
                action=DecisionAction.REJECT,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Rejected low-trust source '{new_fact.source.name}' "
                    f"(trust={breakdown.trust_new:.2f}) contradicting higher-trust "
                    f"memory '{target.object}' (trust={breakdown.trust_old:.2f})."
                ),
                conflict_report=report,
            )

        # Backfilled historical knowledge: new valid time is strictly older than target
        if (
            (t_new < t_old and not new_fact.intent_supersedes)
            or (new_fact.intent_historical and not new_fact.intent_supersedes)
        ) and target.status in {FactStatus.CURRENT, FactStatus.NEEDS_REVIEW, FactStatus.DISPUTED}:
            return Decision(
                action=DecisionAction.COEXIST,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Backfilled historical fact '{new_fact.object}' ({t_new.date()}) "
                    f"is older than current '{target.object}' ({t_old.date()}); "
                    "inserted as HISTORICAL without modifying CURRENT."
                ),
                conflict_report=report,
                details={"backfill": True},
            )

        # Refinement (e.g. 3.12 -> 3.12.1) -> MODIFY
        if report.conflict_type == ConflictType.REFINEMENT:
            if diff < -self.reject_margin:
                return Decision(
                    action=DecisionAction.REJECT,
                    fact_id=new_fact.id,
                    target_fact_id=target.id,
                    score_breakdown=breakdown,
                    reason=(
                        f"Rejected refinement '{new_fact.object}' due to much lower "
                        f"score ({breakdown.total_new:.3f} vs {breakdown.total_old:.3f})."
                    ),
                    conflict_report=report,
                )
            return Decision(
                action=DecisionAction.MODIFY,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Refined '{target.object}' -> '{new_fact.object}' "
                    f"(score {breakdown.total_new:.3f} vs {breakdown.total_old:.3f})."
                ),
                conflict_report=report,
            )

        # Direct conflict resolution
        if diff < -self.reject_margin:
            return Decision(
                action=DecisionAction.REJECT,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Rejected '{new_fact.object}' because score ({breakdown.total_new:.3f}) "
                    f"is significantly below existing '{target.object}' ({breakdown.total_old:.3f})."
                ),
                conflict_report=report,
            )

        # Simultaneous or near-simultaneous disagreement with close scores -> DISPUTE
        if (
            abs(diff) <= self.dispute_margin
            and abs(delta_days) <= 2.0
            and not new_fact.intent_supersedes
        ):
            return Decision(
                action=DecisionAction.DISPUTE,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Disputed between '{target.object}' ({target.source.name}, score={breakdown.total_old:.3f}) "
                    f"and '{new_fact.object}' ({new_fact.source.name}, score={breakdown.total_new:.3f})."
                ),
                conflict_report=report,
            )

        if breakdown.total_new >= breakdown.total_old or (
            new_fact.intent_supersedes and delta_days >= 0 and diff >= -0.05
        ):
            return Decision(
                action=DecisionAction.REPLACE,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Replaced '{target.object}' with newer '{new_fact.object}' "
                    f"(score {breakdown.total_new:.3f} vs {breakdown.total_old:.3f})."
                ),
                conflict_report=report,
            )

        # Close scores even across time without explicit supersede intent -> DISPUTE
        if abs(diff) <= self.dispute_margin:
            return Decision(
                action=DecisionAction.DISPUTE,
                fact_id=new_fact.id,
                target_fact_id=target.id,
                score_breakdown=breakdown,
                reason=(
                    f"Disputed due to close scores ({breakdown.total_new:.3f} vs "
                    f"{breakdown.total_old:.3f}) between '{new_fact.object}' and '{target.object}'."
                ),
                conflict_report=report,
            )

        return Decision(
            action=DecisionAction.REJECT,
            fact_id=new_fact.id,
            target_fact_id=target.id,
            score_breakdown=breakdown,
            reason=(
                f"Rejected '{new_fact.object}' (score {breakdown.total_new:.3f} < "
                f"{breakdown.total_old:.3f})."
            ),
            conflict_report=report,
        )
