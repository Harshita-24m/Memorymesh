"""Question Answering evaluation on LoCoMo splits (EM, Token F1, No-Answer handling)."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any

from eval.splits import load_split_conversations
from locomo_loader import load_locomo
from memorymesh import BaselineRuleExtractor, HybridExtractor, MemoryMesh, NaiveRAG


def _normalize_text(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [tok for tok in cleaned.split() if tok not in {"a", "an", "the"}]


def token_f1(prediction: str, ground_truth: str) -> float:
    """Standard SQuAD/LoCoMo token-level F1 score."""
    pred_toks = _normalize_text(prediction)
    gold_toks = _normalize_text(ground_truth)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pred_toks)
    r = num_same / len(gold_toks)
    return 2 * p * r / (p + r)


def exact_match(prediction: str, ground_truth: str) -> float:
    """Normalized exact match."""
    return 1.0 if _normalize_text(prediction) == _normalize_text(ground_truth) else 0.0


def _extract_concise_span(res_facts: list[Any], question: str, raw_answer: str) -> str:
    """Extract concise answer span from retrieved Fact for extractive QA evaluation."""
    if not res_facts:
        return ""
    top = res_facts[0].fact
    if question.strip().lower().startswith("when ") and top.valid_from is not None:
        return f"{top.valid_from.day} {top.valid_from.strftime('%B %Y')}"
    if top.object:
        return top.object
    return raw_answer


def _eval_qa_for_system(
    system_name: str,
    split_name: str,
    mode: str,  # "naive_rag" | "baseline_mesh" | "improved_mesh"
) -> dict[str, Any]:
    convs = load_split_conversations(split_name)

    em_scores: list[float] = []
    f1_scores: list[float] = []
    contain_scores: list[float] = []
    latencies_ms: list[float] = []
    cat_f1: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}

    adv_total = 0
    adv_abstained = 0
    adv_avoided_trap = 0

    for conv in convs:
        if mode == "naive_rag":
            rag = NaiveRAG()
            for turn in conv.turns:
                rag.add(
                    subject=turn.speaker,
                    predicate="said",
                    object=turn.text,
                    text=f"[{turn.session_timestamp.strftime('%d %B %Y')}] {turn.speaker}: {turn.text}",
                    timestamp=turn.session_timestamp,
                    context={"conversation_id": conv.conversation_id},
                    metadata={"dialogue_id": turn.dialogue_id},
                )
        else:
            ext = BaselineRuleExtractor() if mode == "baseline_mesh" else HybridExtractor()
            mesh = MemoryMesh(
                use_embeddings=False,
                use_nli=False,
                use_llm=False,
                extractor=ext,
            )
            load_locomo(mesh, conversation_ids=[conv.conversation_id])

        for qa in conv.qa_items:
            t0 = time.perf_counter()
            if mode == "naive_rag":
                hits = rag.query(qa.question, top_k=1)
                pred_ans = hits[0].object if hits else ""
                abstained = not bool(hits)
            else:
                res = mesh.query(qa.question, top_k=5, include_history=True)
                abstained = len(res.facts) == 0
                pred_ans = _extract_concise_span(res.facts, qa.question, res.answer)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if qa.category == 5:
                adv_total += 1
                if abstained:
                    adv_abstained += 1
                trap = (qa.adversarial_answer or "").strip().lower()
                if abstained or (trap and trap not in pred_ans.lower()):
                    adv_avoided_trap += 1
                continue

            if not qa.answer:
                continue

            em = exact_match(pred_ans, qa.answer)
            f1 = token_f1(pred_ans, qa.answer)
            gold_norm = " ".join(_normalize_text(qa.answer))
            pred_norm = " ".join(_normalize_text(pred_ans))
            cont = 1.0 if (gold_norm and gold_norm in pred_norm) else 0.0

            em_scores.append(em)
            f1_scores.append(f1)
            contain_scores.append(cont)
            if qa.category in cat_f1:
                cat_f1[qa.category].append(f1)

    n_ans = max(1, len(em_scores))
    return {
        "system": system_name,
        "split": split_name,
        "answer_method": (
            "NaiveRAG top-1 turn TF-IDF chunk"
            if mode == "naive_rag"
            else "Offline extractive/template answer formatting (no generative LLM)"
        ),
        "answerable_questions": len(em_scores),
        "exact_match": round(sum(em_scores) / n_ans, 4),
        "token_f1": round(sum(f1_scores) / n_ans, 4),
        "answer_containment": round(sum(contain_scores) / n_ans, 4),
        "cat1_multihop_f1": round(sum(cat_f1[1]) / max(1, len(cat_f1[1])), 4),
        "cat2_temporal_f1": round(sum(cat_f1[2]) / max(1, len(cat_f1[2])), 4),
        "cat3_opendomain_f1": round(sum(cat_f1[3]) / max(1, len(cat_f1[3])), 4),
        "cat4_singlehop_f1": round(sum(cat_f1[4]) / max(1, len(cat_f1[4])), 4),
        "adversarial_questions": adv_total,
        "no_answer_abstention_rate": round(adv_abstained / max(1, adv_total), 4),
        "adversarial_trap_avoidance": round(adv_avoided_trap / max(1, adv_total), 4),
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
    }


def run_qa_evaluation(split_name: str = "test") -> list[dict[str, Any]]:
    """Compare NaiveRAG, MemoryMesh Baseline, and MemoryMesh Improved on LoCoMo QA."""
    return [
        _eval_qa_for_system("NaiveRAG", split_name, "naive_rag"),
        _eval_qa_for_system("MemoryMesh (Baseline)", split_name, "baseline_mesh"),
        _eval_qa_for_system("MemoryMesh (Improved)", split_name, "improved_mesh"),
    ]


if __name__ == "__main__":
    print(json.dumps(run_qa_evaluation("val"), indent=2))
