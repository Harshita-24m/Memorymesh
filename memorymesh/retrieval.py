"""Context-aware, temporally filtered retrieval and template-based answer formatting."""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Iterable, Optional

from dateutil import parser as date_parser

from memorymesh.schema import (
    Fact,
    FactStatus,
    RetrievalItem,
    RetrievalResult,
    ensure_utc,
)
from memorymesh.similarity import SimilarityEngine, normalize_entity
from memorymesh.temporal import query_as_known_at, query_as_of, query_current
from memorymesh.trust import PredicateRegistry

STATUS_WEIGHTS: dict[FactStatus, float] = {
    FactStatus.CURRENT: 1.0,
    FactStatus.NEEDS_REVIEW: 0.9,
    FactStatus.DISPUTED: 0.75,
    FactStatus.HISTORICAL: 0.45,
    FactStatus.REJECTED: 0.0,
}

_PREDICATE_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpython\b", re.IGNORECASE), "uses_python_version"),
    (re.compile(r"\b(?:os|operating system|ubuntu|debian|linux)\b", re.IGNORECASE), "runs_on_os"),
    (re.compile(r"\b(?:database|db|postgres|mysql|mongo|redis)\b", re.IGNORECASE), "uses_database"),
    (re.compile(r"\b(?:region|hosted|deployed)\b", re.IGNORECASE), "hosted_in_region"),
    (re.compile(r"\b(?:owner|owned|team|maintained)\b", re.IGNORECASE), "owned_by"),
    (re.compile(r"\b(?:port|listen)\b", re.IGNORECASE), "has_port"),
    (re.compile(r"\b(?:depend|require)\b", re.IGNORECASE), "depends_on"),
    (re.compile(r"\b(?:work|employ|company|job)\b", re.IGNORECASE), "works_at"),
    (re.compile(r"\b(?:live|reside|city|location|moved)\b", re.IGNORECASE), "lives_in"),
    (re.compile(r"\b(?:language|speak|program)\b", re.IGNORECASE), "knows_language"),
    (re.compile(r"\b(?:status|health|healthy|degraded)\b", re.IGNORECASE), "status"),
    (re.compile(r"\b(?:package|pip)\b", re.IGNORECASE), "uses_package"),
]

_BELIEF_TIME_RE = re.compile(
    r"\b(?:believe|believed|known|know)\b.*?\b(?:on|at|as of)\s+"
    r"(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|[A-Za-z]+\s+\d{4}|\d{4})",
    re.IGNORECASE,
)
_AS_OF_RE = re.compile(
    r"\b(?:in|on|at|as of)\s+"
    r"(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|[A-Za-z]+\s+\d{4}|\d{4})\b",
    re.IGNORECASE,
)
_CTX_RE = re.compile(
    r"\b(?:in|on|for)\s+(prod(?:uction)?|staging|stg|dev(?:elopment)?|test(?:ing)?|qa)\b",
    re.IGNORECASE,
)
_CTX_MAP = {
    "prod": "prod",
    "production": "prod",
    "staging": "staging",
    "stg": "staging",
    "dev": "dev",
    "development": "dev",
    "test": "test",
    "testing": "test",
    "qa": "qa",
}


class Retriever:
    """Retrieves relevant facts respecting context isolation, temporal bounds, and status."""

    def __init__(
        self,
        similarity: Optional[SimilarityEngine] = None,
        predicates: Optional[PredicateRegistry] = None,
    ) -> None:
        self.similarity = similarity or SimilarityEngine(use_embeddings=False)
        self.predicates = predicates or PredicateRegistry.default()

    @staticmethod
    def _parse_query_cues(
        query_text: str,
        as_of: Optional[datetime],
        as_known_at: Optional[datetime],
        context: Optional[dict[str, str]],
    ) -> tuple[Optional[datetime], Optional[datetime], dict[str, str], Optional[str]]:
        parsed_known = as_known_at
        parsed_as_of = as_of
        parsed_ctx = dict(context or {})

        if parsed_known is None and parsed_as_of is None:
            m_bel = _BELIEF_TIME_RE.search(query_text)
            if m_bel:
                try:
                    parsed_known = ensure_utc(date_parser.parse(m_bel.group(1)))
                except (ValueError, OverflowError):
                    pass
            else:
                m_as = _AS_OF_RE.search(query_text)
                if m_as:
                    expr = m_as.group(1).strip()
                    try:
                        if re.fullmatch(r"\d{4}", expr):
                            parsed_as_of = ensure_utc(datetime(int(expr), 7, 1))
                        else:
                            parsed_as_of = ensure_utc(date_parser.parse(expr))
                    except (ValueError, OverflowError):
                        pass

        if "env" not in parsed_ctx:
            m_ctx = _CTX_RE.search(query_text)
            if m_ctx:
                parsed_ctx["env"] = _CTX_MAP[m_ctx.group(1).lower()]
            elif re.search(r"\b(?:now|current|prod)\b", query_text, re.IGNORECASE):
                parsed_ctx["env"] = "prod"

        pred_hint: Optional[str] = None
        for pattern, pred_name in _PREDICATE_HINTS:
            if pattern.search(query_text):
                pred_hint = pred_name
                break

        return parsed_as_of, parsed_known, parsed_ctx, pred_hint

    @staticmethod
    def _context_matches(fact_ctx: dict[str, str], query_ctx: dict[str, str]) -> bool:
        if not query_ctx:
            return True
        for k, v in query_ctx.items():
            fv = fact_ctx.get(k)
            if k == "env":
                eff_fv = (fv or "prod").lower()
                if eff_fv != v.lower():
                    return False
            else:
                if fv is not None and fv.lower() != v.lower():
                    return False
        return True

    def _resolve_subject_from_query(
        self, query_text: str, facts: Iterable[Fact]
    ) -> Optional[str]:
        q_norm = normalize_entity(query_text)
        known_subjects: dict[str, str] = {}
        for f in facts:
            norm = normalize_entity(f.subject)
            if norm not in known_subjects:
                known_subjects[norm] = f.subject

        # Longest exact substring match in normalized query
        best_norm: Optional[str] = None
        best_len = 0
        for norm in known_subjects:
            if norm and re.search(rf"\b{re.escape(norm)}\b", q_norm):
                if len(norm) > best_len:
                    best_len = len(norm)
                    best_norm = norm
        if best_norm:
            return known_subjects[best_norm]
        return None

    def retrieve(
        self,
        facts: Iterable[Fact],
        query_text: str = "",
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        as_of: Optional[datetime] = None,
        as_known_at: Optional[datetime] = None,
        context: Optional[dict[str, str]] = None,
        include_history: bool = False,
        include_disputed: bool = True,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve ranked, temporally valid, context-filtered facts and answer."""
        all_facts = [f for f in facts if f.status != FactStatus.REJECTED]

        eff_as_of, eff_known_at, eff_ctx, pred_hint = self._parse_query_cues(
            query_text, as_of=as_of, as_known_at=as_known_at, context=context
        )
        eff_subj = subject or (
            self._resolve_subject_from_query(query_text, all_facts) if query_text else None
        )
        eff_pred = (
            self.predicates.canonical_predicate(predicate) if predicate else pred_hint
        )

        # Temporal selection
        if eff_known_at is not None:
            candidates = query_as_known_at(
                all_facts,
                eff_known_at,
                subject=eff_subj,
                predicate=eff_pred,
                context=eff_ctx or None,
            )
        elif eff_as_of is not None:
            candidates = query_as_of(
                all_facts,
                eff_as_of,
                subject=eff_subj,
                predicate=eff_pred,
                context=eff_ctx or None,
            )
        elif include_history:
            candidates = [
                f
                for f in all_facts
                if (eff_subj is None or normalize_entity(f.subject) == normalize_entity(eff_subj))
                and (eff_pred is None or f.predicate == eff_pred)
                and self._context_matches(f.context, eff_ctx)
                and (include_disputed or f.status != FactStatus.DISPUTED)
            ]
        else:
            candidates = query_current(
                all_facts,
                subject=eff_subj,
                predicate=eff_pred,
                context=eff_ctx or None,
                include_disputed=include_disputed,
            )

        # Fallback if predicate hint was too narrow for a generic query
        if not candidates and predicate is None and eff_pred is not None:
            if eff_known_at is not None:
                candidates = query_as_known_at(
                    all_facts, eff_known_at, subject=eff_subj, context=eff_ctx or None
                )
            elif eff_as_of is not None:
                candidates = query_as_of(
                    all_facts, eff_as_of, subject=eff_subj, context=eff_ctx or None
                )
            elif not include_history:
                candidates = query_current(
                    all_facts,
                    subject=eff_subj,
                    context=eff_ctx or None,
                    include_disputed=include_disputed,
                )

        if not candidates:
            return RetrievalResult(
                query=query_text or f"{subject or ''} {predicate or ''}".strip(),
                answer="No matching memory found.",
                facts=[],
                warnings=[],
                provenance=[],
                as_of=eff_as_of or eff_known_at,
                context=eff_ctx,
            )

        # Score relevance
        if query_text.strip():
            texts = [
                f"{f.subject} {f.predicate.replace('_', ' ')} {f.object} {f.raw_text}".strip()
                for f in candidates
            ]
            sim_scores = dict(self.similarity.rank_texts(query_text, texts))
        else:
            sim_scores = {i: 1.0 for i in range(len(candidates))}

        ranked_items: list[RetrievalItem] = []
        for idx, fact in enumerate(candidates):
            rel = sim_scores.get(idx, 0.5)
            if eff_subj and normalize_entity(fact.subject) == normalize_entity(eff_subj):
                rel = max(rel, 0.85)
            if eff_pred and fact.predicate == eff_pred:
                rel = min(1.0, rel + 0.15)
            st_weight = STATUS_WEIGHTS.get(fact.status, 0.5)
            # When explicitly querying as-of or as-known-at, historical facts valid then get full weight
            if eff_as_of is not None or eff_known_at is not None:
                st_weight = max(st_weight, 0.95) if fact.status != FactStatus.DISPUTED else 0.75

            rank_score = round(rel * st_weight * fact.confidence, 4)
            src_names = ", ".join(
                f"{s.name} ({s.type.value})" for s in fact.corroborating_sources
            )
            prov_snip = (
                f"[{fact.status.value}] {fact.subject} {fact.predicate} {fact.object} "
                f"(conf={fact.confidence:.2f}, sources={src_names})"
            )
            ranked_items.append(
                RetrievalItem(
                    fact=fact,
                    relevance=round(rel, 4),
                    rank_score=rank_score,
                    provenance_summary=prov_snip,
                )
            )

        ranked_items.sort(key=lambda item: item.rank_score, reverse=True)
        top_items = ranked_items[:top_k]

        warnings: list[str] = []
        disputed_items = [it for it in top_items if it.fact.status == FactStatus.DISPUTED]
        if disputed_items:
            claims = ", ".join(
                f"'{it.fact.object}' ({it.fact.source.name})" for it in disputed_items
            )
            warnings.append(f"Disputed memory detected: {claims}.")

        for it in top_items:
            if it.fact.status == FactStatus.NEEDS_REVIEW:
                warnings.append(
                    f"Needs review ({it.fact.subject} {it.fact.predicate}): "
                    f"{it.fact.review_reason or 'upstream dependency changed'}"
                )

        answer = self._format_answer(
            query_text=query_text,
            items=top_items,
            eff_as_of=eff_as_of,
            eff_known_at=eff_known_at,
        )

        return RetrievalResult(
            query=query_text or f"{subject or ''} {predicate or ''}".strip(),
            answer=answer,
            facts=top_items,
            warnings=warnings,
            provenance=[it.provenance_summary for it in top_items],
            as_of=eff_as_of or eff_known_at,
            context=eff_ctx,
        )

    @staticmethod
    def _format_answer(
        query_text: str,
        items: list[RetrievalItem],
        eff_as_of: Optional[datetime],
        eff_known_at: Optional[datetime],
    ) -> str:
        if not items:
            return "No matching memory found."

        disputed = [it.fact for it in items if it.fact.status == FactStatus.DISPUTED]
        if disputed and items[0].fact.status == FactStatus.DISPUTED:
            subj = disputed[0].subject
            pred = disputed[0].predicate.replace("_", " ")
            options = " vs ".join(
                f"'{f.object}' (source: {f.source.name})" for f in disputed
            )
            template = f"Disputed answer for {subj} {pred}: {options}."
        else:
            top = items[0].fact
            pred_label = top.predicate.replace("_", " ")
            ctx_part = f" in {top.context}" if top.context else ""
            if eff_known_at is not None:
                time_part = f" (as believed on {eff_known_at.date().isoformat()})"
            elif eff_as_of is not None:
                time_part = f" (valid as of {eff_as_of.date().isoformat()})"
            else:
                time_part = ""
            template = (
                f"{top.subject} {pred_label} {top.object}{ctx_part}{time_part} "
                f"[{top.status.value}, confidence={top.confidence:.2f}, "
                f"source={top.source.name}]."
            )

        # Optional LLM paraphrase only when API key is explicitly present
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key and query_text:
            try:
                import openai

                client = openai.OpenAI(api_key=api_key)
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "system",
                            "content": "Rephrase this verified memory answer concisely without altering any facts or numbers.",
                        },
                        {"role": "user", "content": f"Q: {query_text}\nFact: {template}"},
                    ],
                )
                content = resp.choices[0].message.content
                if content:
                    return content.strip()
            except Exception:
                pass
        return template
