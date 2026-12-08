"""Append-only TF-IDF baseline (NaiveRAG) for benchmark comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from memorymesh.schema import DecisionAction


@dataclass
class NaiveChunk:
    """Single appended memory chunk with no conflict resolution."""

    text: str
    subject: str
    predicate: str
    object: str
    timestamp: Optional[datetime] = None
    context: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class NaiveRAG:
    """Append-only baseline that stores every statement and retrieves via TF-IDF.

    Because it cannot detect contradictions, supersede stale values, reject low-trust
    rumors, or isolate contexts, it serves as the control baseline in benchmarks.
    """

    def __init__(self) -> None:
        self.chunks: list[NaiveChunk] = []

    def add(
        self,
        subject: str,
        predicate: str,
        object: str,
        text: str = "",
        timestamp: Optional[datetime] = None,
        context: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DecisionAction:
        """Append blindly and always return COEXIST (append-only behavior)."""
        rendered = text or f"{subject} {predicate.replace('_', ' ')} {object}"
        self.chunks.append(
            NaiveChunk(
                text=rendered,
                subject=subject,
                predicate=predicate,
                object=object,
                timestamp=timestamp,
                context=dict(context or {}),
                metadata=dict(metadata or {}),
            )
        )
        return DecisionAction.COEXIST

    def query(self, query_text: str, top_k: int = 3) -> list[NaiveChunk]:
        """Return top-k chunks by TF-IDF cosine similarity without temporal/context filtering."""
        if not self.chunks:
            return []
        corpus = [query_text] + [c.text for c in self.chunks]
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            mat = vec.fit_transform(corpus)
            sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        except ValueError:
            sims = [0.0] * len(self.chunks)

        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: float(sims[i]),
            reverse=True,
        )
        return [self.chunks[i] for i in ranked_indices[:top_k]]
