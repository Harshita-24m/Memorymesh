"""Entity normalization, fuzzy matching, TF-IDF similarity, and optional embeddings."""

from __future__ import annotations

import logging
import re
from typing import Iterable, Optional

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

_ABBREVIATIONS: dict[str, str] = {
    "srv": "server",
    "svr": "server",
    "db": "database",
    "prod": "production",
    "stg": "staging",
    "dev": "development",
    "k8s": "kubernetes",
    "py": "python",
    "svc": "service",
    "app": "application",
}

_VERSION_RE = re.compile(r"^\d+(?:\.\d+)+$")


def normalize_entity(text: str) -> str:
    """Normalize an entity name for alias matching.

    Examples:
        "Server A" -> "server a"
        "server-a" -> "server a"
        "srv a"    -> "server a"
        "srv_a"    -> "server a"
    """
    cleaned = re.sub(r"[-_./]+", " ", text.strip().lower())
    cleaned = re.sub(r"[^a-z0-9\s]", "", cleaned)
    tokens = [
        _ABBREVIATIONS.get(tok, tok) for tok in cleaned.split() if tok
    ]
    return " ".join(tokens)


def normalize_value(text: str) -> str:
    """Normalize an object/value string for comparison while preserving version tokens."""
    stripped = text.strip()
    if _VERSION_RE.match(stripped):
        return stripped
    cleaned = re.sub(r"\s+", " ", stripped.lower())
    return cleaned


class SimilarityEngine:
    """Computes entity, predicate, and semantic text similarity.

    Uses rapidfuzz and scikit-learn TF-IDF by default. Optionally loads
    sentence-transformers (all-MiniLM-L6-v2) if installed and locally cached.
    """

    def __init__(
        self,
        use_embeddings: bool = True,
        model_name: str = "all-MiniLM-L6-v2",
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self._embedder = None
        self.embeddings_available = False

        if use_embeddings:
            self._try_load_embedder(local_files_only=local_files_only)

    def _try_load_embedder(self, local_files_only: bool = True) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                self.model_name, local_files_only=local_files_only
            )
            self.embeddings_available = True
            logger.info("Loaded optional SentenceTransformer model: %s", self.model_name)
        except Exception as exc:
            self._embedder = None
            self.embeddings_available = False
            logger.info(
                "Optional embeddings (%s) unavailable (%s); using TF-IDF + rapidfuzz fallback.",
                self.model_name,
                type(exc).__name__,
            )

    def entity_similarity(self, a: str, b: str) -> float:
        """Return normalized similarity in [0.0, 1.0] between two entity names."""
        na = normalize_entity(a)
        nb = normalize_entity(b)
        if not na or not nb:
            return 0.0
        if na == nb:
            return 1.0
        # Require exact match on trailing identifiers (digits or short tags)
        # so "server a" != "server b", "server 1" != "server 10", "alice" != "alice 1".
        ta = na.split()
        tb = nb.split()
        if ta and tb:
            last_a, last_b = ta[-1], tb[-1]
            is_id_a = last_a.isdigit() or len(last_a) == 1
            is_id_b = last_b.isdigit() or len(last_b) == 1
            if (is_id_a or is_id_b) and last_a != last_b:
                return 0.45
        token_score = fuzz.token_sort_ratio(na, nb) / 100.0
        ratio_score = fuzz.ratio(na, nb) / 100.0
        return 0.6 * token_score + 0.4 * ratio_score

    def entities_match(self, a: str, b: str, threshold: float = 0.85) -> bool:
        """Return True if two entity strings refer to the same normalized entity."""
        return self.entity_similarity(a, b) >= threshold

    def text_similarity(self, text_a: str, text_b: str) -> float:
        """Return semantic/lexical similarity in [0.0, 1.0] between two strings."""
        a = text_a.strip().lower()
        b = text_b.strip().lower()
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0

        if self._embedder is not None:
            try:
                vecs = self._embedder.encode([a, b], normalize_embeddings=True)
                sim = float(vecs[0] @ vecs[1])
                return max(0.0, min(1.0, sim))
            except Exception as exc:
                logger.warning("Embedding inference failed (%s); falling back to TF-IDF.", exc)

        # Combine word/char TF-IDF cosine similarity and rapidfuzz token_set_ratio
        try:
            vec_word = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            mat_w = vec_word.fit_transform([a, b])
            word_sim = float(cosine_similarity(mat_w[0:1], mat_w[1:2])[0, 0])
        except ValueError:
            word_sim = 0.0

        try:
            vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
            mat_c = vec_char.fit_transform([a, b])
            char_sim = float(cosine_similarity(mat_c[0:1], mat_c[1:2])[0, 0])
        except ValueError:
            char_sim = 0.0

        fuzzy_sim = fuzz.token_set_ratio(a, b) / 100.0
        return max(0.0, min(1.0, 0.35 * word_sim + 0.35 * char_sim + 0.30 * fuzzy_sim))

    def rank_texts(self, query: str, candidates: Iterable[str]) -> list[tuple[int, float]]:
        """Rank candidate strings against query using TF-IDF (or embeddings) + fuzzy."""
        cand_list = list(candidates)
        if not cand_list:
            return []

        if self._embedder is not None:
            try:
                q_vec = self._embedder.encode([query], normalize_embeddings=True)
                c_vecs = self._embedder.encode(cand_list, normalize_embeddings=True)
                sims = (c_vecs @ q_vec[0]).tolist()
                scored = [(i, max(0.0, min(1.0, float(s)))) for i, s in enumerate(sims)]
                scored.sort(key=lambda item: item[1], reverse=True)
                return scored
            except Exception as exc:
                logger.warning("Embedding ranking failed (%s); falling back to TF-IDF.", exc)

        corpus = [query] + cand_list
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            mat = vec.fit_transform(corpus)
            sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        except ValueError:
            sims = [0.0] * len(cand_list)

        q_norm = normalize_entity(query)
        scored: list[tuple[int, float]] = []
        for idx, cand in enumerate(cand_list):
            c_norm = normalize_entity(cand)
            fuzzy = fuzz.token_set_ratio(q_norm, c_norm) / 100.0 if q_norm and c_norm else 0.0
            score = 0.65 * float(sims[idx]) + 0.35 * fuzzy
            scored.append((idx, max(0.0, min(1.0, score))))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored
