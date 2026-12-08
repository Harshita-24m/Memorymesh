"""Three-layer contradiction detection engine: Rule, Similarity, and optional NLI."""

from __future__ import annotations

import re
from typing import Iterable, Optional

from memorymesh.nli import NLIWrapper
from memorymesh.schema import ConflictReport, ConflictType, Fact, FactStatus
from memorymesh.similarity import SimilarityEngine, normalize_entity, normalize_value
from memorymesh.trust import PredicateRegistry

_NUM_TOKENS_RE = re.compile(r"\d+(?:\.\d+)*")


_PROVENANCE_CONTEXT_KEYS = frozenset(
    {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}
)

_ANTONYM_PREDICATE_PAIRS: dict[str, set[str]] = {
    "likes": {"dislikes", "stopped"},
    "dislikes": {"likes"},
    "prefers": {"dislikes"},
    "does_activity": {"stopped"},
    "works_at": {"stopped"},
    "occupation": {"stopped"},
    "lives_in": {"stopped"},
    "owns": {"stopped"},
    "stopped": {"likes", "does_activity", "works_at", "occupation", "lives_in", "owns"},
}


def _extract_numeric_tokens(text: str) -> list[str]:
    return _NUM_TOKENS_RE.findall(text)


def _is_version_refinement(old_val: str, new_val: str) -> bool:
    """Return True if new_val strictly refines old_val (e.g., 3.12 -> 3.12.1)."""
    old_nums = _extract_numeric_tokens(old_val)
    new_nums = _extract_numeric_tokens(new_val)
    if old_nums and new_nums:
        old_parts = old_nums[0].split(".")
        new_parts = new_nums[0].split(".")
        if len(new_parts) > len(old_parts) and new_parts[: len(old_parts)] == old_parts:
            return True
    old_n = normalize_value(old_val)
    new_n = normalize_value(new_val)
    return new_n.startswith(old_n + ".")


def _is_hierarchy_refinement(old_val: str, new_val: str) -> bool:
    """Return True if new_val refines a region/location hierarchy (e.g. us-east -> us-east-1)."""
    old_n = normalize_value(old_val)
    new_n = normalize_value(new_val)
    if old_n == new_n:
        return False
    if new_n.startswith(old_n + "-") or new_n.startswith(old_n + "/"):
        return True
    if old_n in new_n and len(new_n) > len(old_n) + 2:
        return True
    return False


class ContradictionEngine:
    """Detects conflicts between a candidate Fact and existing Facts using 3 layers:

    1. Rule layer: canonical subject/predicate, cardinality, context isolation, refinement.
    2. Similarity layer: fuzzy entity alias resolution + TF-IDF/embedding paraphrase detection.
    3. NLI layer (optional): cross-encoder contradiction/entailment confidence adjustment.
    """

    def __init__(
        self,
        predicate_registry: Optional[PredicateRegistry] = None,
        similarity_engine: Optional[SimilarityEngine] = None,
        nli_wrapper: Optional[NLIWrapper] = None,
        entity_threshold: float = 0.85,
        paraphrase_threshold: float = 0.88,
    ) -> None:
        self.predicates = predicate_registry or PredicateRegistry.default()
        self.similarity = similarity_engine or SimilarityEngine(use_embeddings=False)
        self.nli = nli_wrapper or NLIWrapper(enabled=False)
        self.entity_threshold = entity_threshold
        self.paraphrase_threshold = paraphrase_threshold

    def canonicalize_predicate(self, predicate: str) -> str:
        """Normalize predicate via registry aliases or similarity fallback."""
        canon = self.predicates.canonical_predicate(predicate)
        if canon in self.predicates.predicates:
            return canon
        best_name = canon
        best_sim = 0.0
        for known in self.predicates.predicates:
            sim = self.similarity.text_similarity(
                predicate.replace("_", " "), known.replace("_", " ")
            )
            if sim > best_sim:
                best_sim = sim
                best_name = known
        if best_sim >= 0.82:
            return best_name
        return canon

    @staticmethod
    def _effective_ctx_value(ctx: dict[str, str], key: str) -> Optional[str]:
        val = ctx.get(key)
        if val is not None:
            return val.strip().lower()
        if key == "env":
            return "prod"
        return None

    def contexts_overlap(
        self, ctx_a: dict[str, str], ctx_b: dict[str, str], context_keys: list[str]
    ) -> tuple[bool, list[str]]:
        """Check whether two fact contexts overlap on all configured context_keys."""
        differing: list[str] = []
        keys_to_check = (
            (set(context_keys) | set(ctx_a.keys()) | set(ctx_b.keys()))
            - _PROVENANCE_CONTEXT_KEYS
        )
        for key in sorted(keys_to_check):
            va = self._effective_ctx_value(ctx_a, key)
            vb = self._effective_ctx_value(ctx_b, key)
            if va != vb:
                # If neither is specified (both None), they overlap; otherwise differ
                if va is not None or vb is not None:
                    differing.append(key)
        return (len(differing) == 0), differing

    def _objects_equivalent(self, obj_a: str, obj_b: str) -> tuple[bool, float, str]:
        """Determine if two objects represent the same value (exact or paraphrase)."""
        na = normalize_value(obj_a)
        nb = normalize_value(obj_b)
        if na == nb:
            return True, 1.0, "exact_normalized_match"

        # Guard: differing numeric/version tokens are never equivalent paraphrases
        nums_a = _extract_numeric_tokens(na)
        nums_b = _extract_numeric_tokens(nb)
        if nums_a != nums_b:
            return False, 0.0, "numeric_mismatch"

        # Common short alias equivalence
        alias_pairs = {
            frozenset({"postgres", "postgresql"}),
            frozenset({"sf", "san francisco"}),
            frozenset({"nyc", "new york", "new york city"}),
            frozenset({"uk", "united kingdom"}),
            frozenset({"us", "usa", "united states"}),
            frozenset({"js", "javascript"}),
            frozenset({"ts", "typescript"}),
            frozenset({"py", "python"}),
        }
        for pair in alias_pairs:
            if na in pair and nb in pair:
                return True, 0.96, "known_value_alias"

        # Single-word distinct identifiers (e.g., "Acme" vs "Globex") should not be merged
        if " " not in na and " " not in nb and len(na) <= 12 and len(nb) <= 12:
            if self.similarity.entity_similarity(na, nb) < 0.92:
                return False, 0.0, "distinct_short_tokens"

        sim = self.similarity.text_similarity(na, nb)
        if sim >= self.paraphrase_threshold:
            return True, sim, f"semantic_paraphrase({sim:.2f})"
        return False, sim, "distinct_values"

    # --- Independent Layer Methods (individually testable) ---

    def run_rule_layer(
        self, candidate: Fact, existing_facts: Iterable[Fact]
    ) -> list[dict]:
        """Layer 1: Symbolic rule check across subject, predicate, cardinality, context."""
        cand_pred = self.canonicalize_predicate(candidate.predicate)
        pred_cfg = self.predicates.get(cand_pred)
        cand_subj_norm = normalize_entity(candidate.subject)

        antonym_preds = _ANTONYM_PREDICATE_PAIRS.get(cand_pred, set())
        matches: list[dict] = []
        for old in existing_facts:
            if old.status == FactStatus.REJECTED:
                continue
            old_pred = self.canonicalize_predicate(old.predicate)
            is_antonym_pred = old_pred in antonym_preds
            if old_pred != cand_pred and not is_antonym_pred:
                continue

            subj_exact = normalize_entity(old.subject) == cand_subj_norm
            subj_sim = 1.0 if subj_exact else self.similarity.entity_similarity(
                candidate.subject, old.subject
            )
            if subj_sim < self.entity_threshold:
                continue

            overlap, diff_keys = self.contexts_overlap(
                candidate.context, old.context, pred_cfg.context_keys
            )
            if not overlap:
                matches.append(
                    {
                        "fact": old,
                        "conflict_type": ConflictType.CONTEXTUAL,
                        "rule_score": 0.1,
                        "subj_sim": subj_sim,
                        "evidence": f"Context differs on {diff_keys}: {candidate.context} vs {old.context}",
                    }
                )
                continue

            equiv, obj_sim, eq_reason = self._objects_equivalent(old.object, candidate.object)
            if is_antonym_pred:
                na = normalize_value(old.object)
                nb = normalize_value(candidate.object)
                if equiv or (na and nb and (na in nb or nb in na)):
                    matches.append(
                        {
                            "fact": old,
                            "conflict_type": ConflictType.DIRECT,
                            "rule_score": 0.92,
                            "subj_sim": subj_sim,
                            "evidence": (
                                f"Opposing polarity/cessation '{cand_pred}' contradicts '{old_pred}' "
                                f"on '{old.subject}' for '{old.object}'"
                            ),
                        }
                    )
                continue

            if equiv:
                matches.append(
                    {
                        "fact": old,
                        "conflict_type": ConflictType.DUPLICATE,
                        "rule_score": 0.95,
                        "subj_sim": subj_sim,
                        "evidence": f"Same value ({eq_reason}): '{old.object}' ~ '{candidate.object}'",
                    }
                )
                continue

            if pred_cfg.cardinality == "multi":
                matches.append(
                    {
                        "fact": old,
                        "conflict_type": ConflictType.NONE,
                        "rule_score": 0.0,
                        "subj_sim": subj_sim,
                        "evidence": f"Multi-cardinality predicate '{cand_pred}' allows multiple objects.",
                    }
                )
                continue

            # Check refinement rules
            if pred_cfg.refinement_rule == "version_prefix" and _is_version_refinement(
                old.object, candidate.object
            ):
                matches.append(
                    {
                        "fact": old,
                        "conflict_type": ConflictType.REFINEMENT,
                        "rule_score": 0.85,
                        "subj_sim": subj_sim,
                        "evidence": f"Version refinement: '{old.object}' -> '{candidate.object}'",
                    }
                )
                continue
            if pred_cfg.refinement_rule == "hierarchy_prefix" and _is_hierarchy_refinement(
                old.object, candidate.object
            ):
                matches.append(
                    {
                        "fact": old,
                        "conflict_type": ConflictType.REFINEMENT,
                        "rule_score": 0.85,
                        "subj_sim": subj_sim,
                        "evidence": f"Hierarchy refinement: '{old.object}' -> '{candidate.object}'",
                    }
                )
                continue

            matches.append(
                {
                    "fact": old,
                    "conflict_type": ConflictType.DIRECT,
                    "rule_score": 0.90,
                    "subj_sim": subj_sim,
                    "evidence": (
                        f"Single-cardinality '{cand_pred}' conflict on '{old.subject}': "
                        f"'{old.object}' vs '{candidate.object}'"
                    ),
                }
            )
        return matches

    def run_similarity_layer(
        self, candidate: Fact, target: Fact
    ) -> tuple[float, str]:
        """Layer 2: Compute entity and surface similarity evidence."""
        subj_sim = self.similarity.entity_similarity(candidate.subject, target.subject)
        pred_sim = self.similarity.text_similarity(
            candidate.predicate.replace("_", " "), target.predicate.replace("_", " ")
        )
        obj_sim = self.similarity.text_similarity(candidate.object, target.object)
        # Higher score = stronger match on subject+predicate (so difference in object is meaningful)
        anchor_score = 0.6 * subj_sim + 0.4 * pred_sim
        detail = f"subj_sim={subj_sim:.2f}, pred_sim={pred_sim:.2f}, obj_sim={obj_sim:.2f}"
        return anchor_score, detail

    def run_nli_layer(self, candidate: Fact, target: Fact) -> tuple[float, str]:
        """Layer 3: Optional NLI contradiction/entailment boost."""
        if not self.nli.available:
            return 0.0, "NLI unavailable (skipped)"
        premise = target.raw_text or f"{target.subject} {target.predicate.replace('_', ' ')} {target.object}"
        hypothesis = candidate.raw_text or f"{candidate.subject} {candidate.predicate.replace('_', ' ')} {candidate.object}"
        res = self.nli.predict(premise, hypothesis)
        if not res.available:
            return 0.0, "NLI skipped"
        contra = res.scores.get("contradiction", 0.0)
        entail = res.scores.get("entailment", 0.0)
        delta = 0.15 * contra - 0.15 * entail
        return delta, f"NLI={res.label} (contra={contra:.2f}, entail={entail:.2f})"

    def detect(
        self, candidate: Fact, existing_facts: Iterable[Fact]
    ) -> ConflictReport:
        """Evaluate candidate against existing_facts and return the primary ConflictReport."""
        fact_list = list(existing_facts)
        if not fact_list:
            return ConflictReport(
                conflict_type=ConflictType.NONE,
                score=0.0,
                evidence=["No existing facts in memory."],
                layer_scores={"rule": 0.0, "similarity": 0.0, "nli": 0.0},
            )

        matches = self.run_rule_layer(candidate, fact_list)
        if not matches:
            return ConflictReport(
                conflict_type=ConflictType.NONE,
                score=0.0,
                evidence=["No matching subject/predicate found in existing memory."],
                layer_scores={"rule": 0.0, "similarity": 0.0, "nli": 0.0},
            )

        # Priority order:
        # 1. Exact DUPLICATE with an active fact (CURRENT/DISPUTED/NEEDS_REVIEW)
        # 2. REFINEMENT or DIRECT against active facts
        # 3. CONTEXTUAL (only if no active conflict in same context)
        # 4. DUPLICATE against historical fact (if backfilled exact repeat)
        def _priority(m: dict) -> tuple[int, int, float]:
            f: Fact = m["fact"]
            ctype: ConflictType = m["conflict_type"]
            is_active = 1 if f.status in {
                FactStatus.CURRENT,
                FactStatus.DISPUTED,
                FactStatus.NEEDS_REVIEW,
            } else 0
            type_rank = {
                ConflictType.DUPLICATE: 5 if is_active else 2,
                ConflictType.REFINEMENT: 4 if is_active else 1,
                ConflictType.DIRECT: 4 if is_active else 1,
                ConflictType.CONTEXTUAL: 1,
                ConflictType.NONE: 0,
            }[ctype]
            # For active facts or backfilled history, prefer most recent valid_from
            ts = f.valid_from.timestamp() if f.valid_from else f.recorded_at.timestamp()
            return (type_rank, is_active, ts)

        best = max(matches, key=_priority)
        target: Fact = best["fact"]
        ctype: ConflictType = best["conflict_type"]
        rule_score: float = best["rule_score"]

        sim_score, sim_detail = self.run_similarity_layer(candidate, target)
        nli_delta, nli_detail = self.run_nli_layer(candidate, target)

        if ctype in {ConflictType.DIRECT, ConflictType.REFINEMENT}:
            combined = max(0.0, min(1.0, 0.7 * rule_score + 0.3 * sim_score + nli_delta))
        elif ctype == ConflictType.DUPLICATE:
            combined = max(0.0, min(1.0, 0.75 * rule_score + 0.25 * sim_score))
        else:
            combined = max(0.0, min(1.0, rule_score))

        evidence = [best["evidence"], f"Similarity layer: {sim_detail}", f"NLI layer: {nli_detail}"]
        return ConflictReport(
            conflict_type=ctype,
            score=round(combined, 4),
            evidence=evidence,
            matched_fact_id=target.id,
            layer_scores={
                "rule": round(rule_score, 4),
                "similarity": round(sim_score, 4),
                "nli": round(nli_delta, 4),
            },
        )
