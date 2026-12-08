"""Optional NLI contradiction scoring wrapper with graceful offline fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class NLIResult:
    """Result of evaluating premise vs. hypothesis via an NLI cross-encoder."""

    label: str  # "entailment" | "contradiction" | "neutral" | "unavailable"
    scores: dict[str, float] = field(default_factory=dict)
    available: bool = False


class NLIWrapper:
    """Optional wrapper around cross-encoder/nli-deberta-v3-small.

    Fully skipped if transformers/sentence-transformers or local weights are
    unavailable. Never downloads or crashes when offline.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        enabled: bool = True,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self.available = False
        self._id2label: dict[int, str] = {0: "contradiction", 1: "entailment", 2: "neutral"}

        if enabled:
            self._try_load(local_files_only=local_files_only)

    def _try_load(self, local_files_only: bool = True) -> None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=local_files_only
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=local_files_only
            )
            self._model.eval()
            if getattr(self._model.config, "id2label", None):
                self._id2label = {
                    int(k): str(v).lower()
                    for k, v in self._model.config.id2label.items()
                }
            self.available = True
            logger.info("Loaded optional NLI model: %s", self.model_name)
        except Exception as exc:
            self._model = None
            self._tokenizer = None
            self.available = False
            logger.info(
                "Optional NLI model (%s) unavailable (%s); skipping NLI layer.",
                self.model_name,
                type(exc).__name__,
            )

    def predict(self, premise: str, hypothesis: str) -> NLIResult:
        """Score premise vs hypothesis for contradiction/entailment/neutral."""
        if not self.available or self._model is None or self._tokenizer is None:
            return NLIResult(label="unavailable", scores={}, available=False)
        if not premise.strip() or not hypothesis.strip():
            return NLIResult(label="neutral", scores={"neutral": 1.0}, available=True)

        try:
            import torch

            inputs = self._tokenizer(
                premise,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            )
            with torch.no_grad():
                logits = self._model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1).tolist()

            scores = {
                self._id2label.get(i, f"label_{i}"): float(p)
                for i, p in enumerate(probs)
            }
            top_label = max(scores, key=lambda k: scores[k])
            return NLIResult(label=top_label, scores=scores, available=True)
        except Exception as exc:
            logger.warning("NLI prediction failed (%s); skipping NLI layer.", exc)
            return NLIResult(label="unavailable", scores={}, available=False)
