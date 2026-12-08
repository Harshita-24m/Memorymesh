"""Core data models, enums, and datetime utilities for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize a datetime to timezone-aware UTC.

    Naive datetimes are assumed to be in UTC.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def utc_now() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


class SourceType(str, Enum):
    """Supported provenance source types."""

    DOC = "doc"
    SLACK = "slack"
    EMAIL = "email"
    USER = "user"
    FORUM = "forum"
    SYSTEM = "system"


class FactStatus(str, Enum):
    """Lifecycle status of a stored fact."""

    CURRENT = "CURRENT"
    HISTORICAL = "HISTORICAL"
    DISPUTED = "DISPUTED"
    REJECTED = "REJECTED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class DecisionAction(str, Enum):
    """Decision policy actions for incoming facts."""

    REPLACE = "REPLACE"
    MODIFY = "MODIFY"
    COEXIST = "COEXIST"
    REJECT = "REJECT"
    DISPUTE = "DISPUTE"
    MERGE = "MERGE"


class ConflictType(str, Enum):
    """Classification of conflict between an incoming fact and existing memory."""

    DIRECT = "DIRECT"
    REFINEMENT = "REFINEMENT"
    CONTEXTUAL = "CONTEXTUAL"
    DUPLICATE = "DUPLICATE"
    NONE = "NONE"


class Source(BaseModel):
    """Provenance metadata describing where a fact originated."""

    name: str
    type: SourceType = SourceType.USER
    timestamp: datetime = Field(default_factory=utc_now)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _normalize_ts(cls, v: Any) -> datetime:
        if isinstance(v, str):
            from dateutil import parser as date_parser

            v = date_parser.parse(v)
        if isinstance(v, datetime):
            normalized = ensure_utc(v)
            assert normalized is not None
            return normalized
        raise ValueError(f"Invalid timestamp: {v!r}")


class Fact(BaseModel):
    """A structured memory unit with bitemporal validity and provenance."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    subject: str
    predicate: str
    object: str
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    recorded_at: datetime = Field(default_factory=utc_now)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    context: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: Source
    status: FactStatus = FactStatus.CURRENT
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    version: int = Field(default=1, ge=1)
    raw_text: str = ""
    corroborating_sources: list[Source] = Field(default_factory=list)
    corroboration_count: int = Field(default=1, ge=1)
    review_reason: Optional[str] = None
    intent_historical: bool = False
    intent_supersedes: bool = False

    @field_validator("valid_from", "valid_to", "recorded_at", mode="before")
    @classmethod
    def _normalize_dt(cls, v: Any) -> Optional[datetime]:
        if v is None:
            return None
        if isinstance(v, str):
            from dateutil import parser as date_parser

            v = date_parser.parse(v)
        if isinstance(v, datetime):
            return ensure_utc(v)
        raise ValueError(f"Invalid datetime: {v!r}")

    def model_post_init(self, __context: Any) -> None:
        if not self.corroborating_sources:
            self.corroborating_sources = [self.source]
        self.corroboration_count = max(
            self.corroboration_count, len(self.unique_source_keys())
        )

    def unique_source_keys(self) -> set[tuple[str, str]]:
        """Return unique (source.type, source.name) identifiers."""
        keys = {(self.source.type.value, self.source.name.strip().lower())}
        for src in self.corroborating_sources:
            keys.add((src.type.value, src.name.strip().lower()))
        return keys

    def add_corroboration(self, source: Source) -> bool:
        """Add an independent corroborating source if not already present.

        Returns True if a new independent source was added.
        """
        key = (source.type.value, source.name.strip().lower())
        existing = self.unique_source_keys()
        if key in existing:
            return False
        self.corroborating_sources.append(source)
        self.corroboration_count = len(self.unique_source_keys())
        return True


class ConflictReport(BaseModel):
    """Output of the three-layer contradiction detection engine."""

    conflict_type: ConflictType = ConflictType.NONE
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    matched_fact_id: Optional[str] = None
    layer_scores: dict[str, float] = Field(default_factory=dict)


class ScoreBreakdown(BaseModel):
    """Detailed numeric scoring comparison between new and existing facts."""

    recency_new: float
    recency_old: float
    trust_new: float
    trust_old: float
    confidence_new: float
    confidence_old: float
    corroboration_new: float
    corroboration_old: float
    total_new: float
    total_old: float
    weights: dict[str, float]


class Decision(BaseModel):
    """Policy decision returned when ingesting a fact into MemoryMesh."""

    action: DecisionAction
    fact_id: str
    target_fact_id: Optional[str] = None
    score_breakdown: Optional[ScoreBreakdown] = None
    reason: str
    conflict_report: Optional[ConflictReport] = None
    affected_fact_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ProvenanceEvent(BaseModel):
    """Immutable audit log entry capturing state transitions."""

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=utc_now)
    action: str
    fact_id: str
    target_fact_id: Optional[str] = None
    actor: str
    source_type: str
    before_state: Optional[dict[str, Any]] = None
    after_state: Optional[dict[str, Any]] = None
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _normalize_ts(cls, v: Any) -> datetime:
        if isinstance(v, str):
            from dateutil import parser as date_parser

            v = date_parser.parse(v)
        if isinstance(v, datetime):
            normalized = ensure_utc(v)
            assert normalized is not None
            return normalized
        raise ValueError(f"Invalid timestamp: {v!r}")


class PredicateConfig(BaseModel):
    """Configuration for a predicate loaded from predicates.yaml."""

    name: str
    cardinality: Literal["single", "multi"] = "single"
    context_keys: list[str] = Field(default_factory=list)
    refinement_rule: Optional[str] = None
    dependents: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


class RetrievalItem(BaseModel):
    """A ranked fact returned by context-aware retrieval."""

    fact: Fact
    relevance: float
    rank_score: float
    provenance_summary: str


class RetrievalResult(BaseModel):
    """Response object returned by MemoryMesh.query()."""

    query: str
    answer: str
    facts: list[RetrievalItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provenance: list[str] = Field(default_factory=list)
    as_of: Optional[datetime] = None
    context: dict[str, str] = Field(default_factory=dict)
