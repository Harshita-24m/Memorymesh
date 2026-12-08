"""Context-aware, entity/predicate-aware, bitemporal retrieval and answer formatting."""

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

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "done", "have", "has", "had", "will", "would",
        "could", "should", "can", "may", "might", "must", "shall",
        "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "about",
        "into", "over", "under", "between", "through", "during", "before", "after",
        "and", "or", "but", "if", "so", "than", "that", "this", "these", "those",
        "i", "me", "my", "we", "our", "you", "your", "he", "him", "his",
        "she", "her", "hers", "they", "them", "their", "it", "its",
        "now", "currently", "previously", "formerly", "ever", "any", "both",
    }
)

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
    (re.compile(r"\b(?:allergic|allergy)\b", re.IGNORECASE), "allergic_to"),
    (re.compile(r"\b(?:prefer|favorite)\b", re.IGNORECASE), "prefers"),
    (re.compile(r"\b(?:paint|painted|wrote|created|baked|photo|picture)\b", re.IGNORECASE), "created"),
    (re.compile(r"\b(?:join|joined)\b", re.IGNORECASE), "joined"),
    (re.compile(r"\b(?:study|studied|major|degree|college|university|education)\b", re.IGNORECASE), "education"),
]

_BELIEF_TIME_RE = re.compile(
    r"\b(?:believe|believed|known|know)\b.*?\b(?:on|at|as of)\s+"
    r"(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|[A-Za-z]+\s+\d{4}|\d{4})",
    re.IGNORECASE,
)
_AS_OF_RE = re.compile(
    r"\b(?:in|on|at|as of)\s+"
    r"(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{4}|\d{4})\b",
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


def _content_tokens(text: str) -> set[str]:
    """Extract lowercase non-stopword alphanumeric tokens and 5-char stems for matching."""
    toks = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower())
    out: set[str] = set()
    for t in toks:
        if t not in _STOPWORDS and len(t) > 1:
            out.add(t)
            if len(t) >= 6 and t.isalpha():
                out.add(t[:5])
    return out


class Retriever:
    """Retrieves relevant facts respecting context isolation, temporal bounds, provenance, and status."""

    def __init__(
        self,
        similarity: Optional[SimilarityEngine] = None,
        predicates: Optional[PredicateRegistry] = None,
        min_relevance: float = 0.08,
    ) -> None:
        self.similarity = similarity or SimilarityEngine(use_embeddings=False)
        self.predicates = predicates or PredicateRegistry.default()
        self.min_relevance = min_relevance

    @staticmethod
    def _parse_query_cues(
        query_text: str,
        as_of: Optional[datetime],
        as_known_at: Optional[datetime],
        context: Optional[dict[str, str]],
    ) -> tuple[Optional[datetime], Optional[datetime], dict[str, str], Optional[str], bool]:
        parsed_known = as_known_at
        parsed_as_of = as_of
        parsed_ctx = dict(context or {})
        as_of_from_text = False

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
                        as_of_from_text = parsed_as_of is not None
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

        return parsed_as_of, parsed_known, parsed_ctx, pred_hint, as_of_from_text

    @staticmethod
    def _context_matches(fact_ctx: dict[str, str], query_ctx: dict[str, str]) -> bool:
        if not query_ctx:
            return True
        for k, v in query_ctx.items():
            if k in {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}:
                continue
            fv = fact_ctx.get(k)
            if k == "env":
                eff_fv = (fv or "prod").lower()
                if eff_fv != v.lower():
                    return False
            else:
                if fv is not None and fv.lower() != v.lower():
                    return False
        return True

    def _resolve_subjects_from_query(
        self, query_text: str, facts: Iterable[Fact]
    ) -> list[str]:
        """Find all known subjects mentioned in query_text (ordered longest-first)."""
        q_norm = normalize_entity(query_text)
        known_subjects: dict[str, str] = {}
        for f in facts:
            norm = normalize_entity(f.subject)
            if norm and norm not in known_subjects:
                known_subjects[norm] = f.subject

        matched: list[tuple[int, str]] = []
        for norm, raw in known_subjects.items():
            if re.search(rf"\b{re.escape(norm)}\b", q_norm):
                matched.append((len(norm), raw))
        matched.sort(key=lambda item: item[0], reverse=True)
        return [m[1] for m in matched]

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

        eff_as_of, eff_known_at, eff_ctx, pred_hint, as_of_from_text = self._parse_query_cues(
            query_text, as_of=as_of, as_known_at=as_known_at, context=context
        )
        matched_subjects = (
            [subject]
            if subject
            else (self._resolve_subjects_from_query(query_text, all_facts) if query_text else [])
        )
        # Only hard-filter by subject when explicitly provided or unambiguously single-subject technical query
        explicit_pred = (
            self.predicates.canonical_predicate(predicate) if predicate else None
        )
        eff_pred_boost = explicit_pred or pred_hint

        def _select_candidates(
            use_as_of: Optional[datetime],
            use_subj: Optional[str],
            use_pred: Optional[str],
        ) -> list[Fact]:
            if eff_known_at is not None:
                return query_as_known_at(
                    all_facts,
                    eff_known_at,
                    subject=use_subj,
                    predicate=use_pred,
                    context=eff_ctx or None,
                )
            if use_as_of is not None:
                return query_as_of(
                    all_facts,
                    use_as_of,
                    subject=use_subj,
                    predicate=use_pred,
                    context=eff_ctx or None,
                )
            if include_history:
                return [
                    f
                    for f in all_facts
                    if (use_subj is None or normalize_entity(f.subject) == normalize_entity(use_subj))
                    and (use_pred is None or f.predicate == use_pred)
                    and self._context_matches(f.context, eff_ctx)
                    and (include_disputed or f.status != FactStatus.DISPUTED)
                ]
            return query_current(
                all_facts,
                subject=use_subj,
                predicate=use_pred,
                context=eff_ctx or None,
                include_disputed=include_disputed,
            )

        # If caller explicitly passed subject/predicate, honor strict filtering
        filter_subj = subject if subject else (matched_subjects[0] if len(matched_subjects) == 1 and explicit_pred else None)
        candidates = _select_candidates(eff_as_of, filter_subj, explicit_pred)

        # If natural-language date filter yielded nothing (e.g. date mentioned in text but not valid_from), widen
        if not candidates and as_of_from_text and as_of is None:
            candidates = _select_candidates(None, filter_subj, explicit_pred)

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

        def _score_candidates(cand_list: list[Fact]) -> list[RetrievalItem]:
            if not cand_list:
                return []
            if query_text.strip():
                texts = [
                    f"{f.subject} {f.predicate.replace('_', ' ')} {f.object} {f.raw_text}".strip()
                    for f in cand_list
                ]
                sim_scores = dict(self.similarity.rank_texts(query_text, texts))
            else:
                sim_scores = {i: 1.0 for i in range(len(cand_list))}

            q_tokens = _content_tokens(query_text)
            matched_subj_norms = {normalize_entity(s) for s in matched_subjects}
            matched_subj_tokens: set[str] = set()
            for sn in matched_subj_norms:
                matched_subj_tokens.update(sn.split())
            non_entity_q_tokens = q_tokens - matched_subj_tokens

            items: list[RetrievalItem] = []
            for idx, fact in enumerate(cand_list):
                sem = sim_scores.get(idx, 0.0)
                fact_norm_subj = normalize_entity(fact.subject)
                fact_text = f"{fact.subject} {fact.predicate.replace('_', ' ')} {fact.object} {fact.raw_text}"
                f_tokens = _content_tokens(fact_text)

                kw_overlap = (
                    len(q_tokens & f_tokens) / max(1, len(q_tokens))
                    if q_tokens
                    else 1.0
                )
                non_ent_overlap = (
                    len(non_entity_q_tokens & f_tokens) / max(1, len(non_entity_q_tokens))
                    if non_entity_q_tokens
                    else kw_overlap
                )

                subj_hit = fact_norm_subj in matched_subj_norms or any(
                    fact_norm_subj.startswith(sn + " ") or sn in fact_norm_subj.split()
                    for sn in matched_subj_norms
                )
                obj_hit = False
                if query_text.strip():
                    obj_toks = _content_tokens(fact.object)
                    obj_hit = len(non_entity_q_tokens & obj_toks) > 0

                # Guard against returning irrelevant facts that only share a person's name or stopword
                if query_text.strip() and subject is None and predicate is None:
                    if non_entity_q_tokens:
                        if non_ent_overlap == 0.0 and sem < 0.22 and not obj_hit and fact.predicate != eff_pred_boost:
                            continue
                    elif not subj_hit and kw_overlap == 0.0 and sem < 0.15:
                        continue

                entity_bonus = 0.0
                if subject and fact_norm_subj == normalize_entity(subject):
                    entity_bonus = 0.35
                elif fact_norm_subj in matched_subj_norms:
                    entity_bonus = 0.28
                elif subj_hit:
                    entity_bonus = 0.16

                pred_bonus = 0.0
                if explicit_pred and fact.predicate == explicit_pred:
                    pred_bonus = 0.20
                elif eff_pred_boost and fact.predicate == eff_pred_boost:
                    pred_bonus = 0.12

                if not query_text.strip():
                    rel = 1.0
                else:
                    rel = min(1.0, 0.35 * sem + 0.45 * kw_overlap + entity_bonus + pred_bonus)
                    if subject and fact_norm_subj == normalize_entity(subject):
                        rel = max(rel, 0.85)
                    if rel < self.min_relevance and subject is None and predicate is None:
                        continue

                st_weight = STATUS_WEIGHTS.get(fact.status, 0.5)
                if eff_as_of is not None or eff_known_at is not None:
                    st_weight = max(st_weight, 0.95) if fact.status != FactStatus.DISPUTED else 0.75

                corrob_boost = min(1.05, 0.96 + 0.03 * fact.corroboration_count)
                rank_score = round(rel * st_weight * fact.confidence * corrob_boost, 4)

                src_names = ", ".join(
                    f"{s.name} ({s.type.value})" for s in fact.corroborating_sources
                )
                dia_tag = f", dia_id={fact.metadata['dialogue_id']}" if fact.metadata.get("dialogue_id") else ""
                prov_snip = (
                    f"[{fact.status.value}] {fact.subject} {fact.predicate} {fact.object} "
                    f"(conf={fact.confidence:.2f}, sources={src_names}{dia_tag})"
                )
                items.append(
                    RetrievalItem(
                        fact=fact,
                        relevance=round(rel, 4),
                        rank_score=rank_score,
                        provenance_summary=prov_snip,
                    )
                )
            return items

        ranked_items = _score_candidates(candidates)
        # If an auto-parsed date from question text filtered out the actual matching fact, retry without it
        if not ranked_items and as_of_from_text and as_of is None:
            ranked_items = _score_candidates(_select_candidates(None, filter_subj, explicit_pred))

        if not ranked_items:
            return RetrievalResult(
                query=query_text or f"{subject or ''} {predicate or ''}".strip(),
                answer="No matching memory found.",
                facts=[],
                warnings=[],
                provenance=[],
                as_of=eff_as_of or eff_known_at,
                context=eff_ctx,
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
            elif query_text.strip().lower().startswith("when ") and top.valid_from is not None:
                date_human = f"{top.valid_from.day} {top.valid_from.strftime('%B %Y')}"
                time_part = f" on {date_human}"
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
