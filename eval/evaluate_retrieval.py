"""Retrieval evaluation on LoCoMo splits using official evidence dialogue IDs."""

from __future__ import annotations

import json
import time
from typing import Any

from eval.splits import load_split_conversations
from locomo_loader import load_locomo
from memorymesh import BaselineRuleExtractor, HybridExtractor, MemoryMesh, NaiveRAG


def _eval_retrieval_for_system(
    system_name: str,
    split_name: str,
    mode: str,  # "naive_rag" | "baseline_mesh" | "improved_mesh"
) -> dict[str, Any]:
    convs = load_split_conversations(split_name)

    r1_list: list[float] = []
    r5_list: list[float] = []
    r10_list: list[float] = []
    p1_list: list[float] = []
    p5_list: list[float] = []
    p10_list: list[float] = []
    mrr_list: list[float] = []
    hit5_list: list[int] = []
    latencies_ms: list[float] = []
    total_stored_items = 0
    total_storage_bytes = 0

    for conv in convs:
        if mode == "naive_rag":
            rag = NaiveRAG()
            for turn in conv.turns:
                rag.add(
                    subject=turn.speaker,
                    predicate="said",
                    object=turn.text,
                    text=f"[{turn.session_timestamp.date().isoformat()}] {turn.speaker}: {turn.text}",
                    timestamp=turn.session_timestamp,
                    context={"conversation_id": conv.conversation_id},
                    metadata={"dialogue_id": turn.dialogue_id},
                )
            total_stored_items += len(rag.chunks)
            total_storage_bytes += sum(len(c.text.encode("utf-8")) for c in rag.chunks)
        else:
            ext = BaselineRuleExtractor() if mode == "baseline_mesh" else HybridExtractor()
            mesh = MemoryMesh(
                use_embeddings=False,
                use_nli=False,
                use_llm=False,
                extractor=ext,
            )
            load_locomo(mesh, conversation_ids=[conv.conversation_id])
            total_stored_items += len(mesh.graph.all_facts())
            total_storage_bytes += len(json.dumps(mesh.graph.export_json()).encode("utf-8"))

        for qa in conv.qa_items:
            if qa.category == 5 or not qa.evidence:
                continue
            gold_ev = set(qa.evidence)

            t0 = time.perf_counter()
            if mode == "naive_rag":
                hits = rag.query(qa.question, top_k=10)
                retrieved_dids = [h.metadata.get("dialogue_id", "") for h in hits]
            else:
                res = mesh.query(qa.question, top_k=10, include_history=True)
                retrieved_dids = [
                    it.fact.metadata.get("dialogue_id")
                    or it.fact.source.name.split(":")[-1]
                    for it in res.facts
                ]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            # Deduplicate ranked dialogue IDs preserving rank order
            seen: set[str] = set()
            ranked_unique: list[str] = []
            for did in retrieved_dids:
                if did and did not in seen:
                    seen.add(did)
                    ranked_unique.append(did)

            top1 = ranked_unique[:1]
            top5 = ranked_unique[:5]
            top10 = ranked_unique[:10]

            r1_list.append(len(set(top1) & gold_ev) / len(gold_ev))
            r5_list.append(len(set(top5) & gold_ev) / len(gold_ev))
            r10_list.append(len(set(top10) & gold_ev) / len(gold_ev))

            p1_list.append(len(set(top1) & gold_ev) / max(1, len(top1)) if top1 else 0.0)
            p5_list.append(len(set(top5) & gold_ev) / max(1, len(top5)) if top5 else 0.0)
            p10_list.append(len(set(top10) & gold_ev) / max(1, len(top10)) if top10 else 0.0)

            hit5_list.append(1 if (set(top5) & gold_ev) else 0)

            rr = 0.0
            for rank_idx, did in enumerate(ranked_unique[:10], 1):
                if did in gold_ev:
                    rr = 1.0 / rank_idx
                    break
            mrr_list.append(rr)

    n = max(1, len(r1_list))
    return {
        "system": system_name,
        "split": split_name,
        "queries_evaluated": len(r1_list),
        "recall_at_1": round(sum(r1_list) / n, 4),
        "recall_at_5": round(sum(r5_list) / n, 4),
        "recall_at_10": round(sum(r10_list) / n, 4),
        "precision_at_1": round(sum(p1_list) / n, 4),
        "precision_at_5": round(sum(p5_list) / n, 4),
        "precision_at_10": round(sum(p10_list) / n, 4),
        "mrr": round(sum(mrr_list) / n, 4),
        "evidence_hit_rate_at_5": round(sum(hit5_list) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
        "stored_items": total_stored_items,
        "storage_bytes": total_storage_bytes,
    }


def run_retrieval_evaluation(split_name: str = "test") -> list[dict[str, Any]]:
    """Compare NaiveRAG, MemoryMesh Baseline, and MemoryMesh Improved on retrieval."""
    return [
        _eval_retrieval_for_system("NaiveRAG", split_name, "naive_rag"),
        _eval_retrieval_for_system("MemoryMesh (Baseline)", split_name, "baseline_mesh"),
        _eval_retrieval_for_system("MemoryMesh (Improved)", split_name, "improved_mesh"),
    ]


if __name__ == "__main__":
    print(json.dumps(run_retrieval_evaluation("val"), indent=2))
