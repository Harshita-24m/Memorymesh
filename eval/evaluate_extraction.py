"""Fact extraction evaluation: BaselineRuleExtractor vs RuleExtractor vs HybridExtractor."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from eval.splits import load_split_conversations
from memorymesh import BaselineRuleExtractor, HybridExtractor, RuleExtractor, Source, SourceType

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GOLD_PATH = ROOT_DIR / "data" / "extraction_gold.json"

_BAD_OBJECTS = {"", "it", "this", "that", "them", "awesome", "great", "cool", "fun", "in", "out"}
_BAD_SUBJECTS = {"", "it", "this", "that", "who", "what", "hey", "yeah", "wow", "sounds", "looks"}


def _norm_triple(subj: str, pred: str, obj: str) -> tuple[str, str, str]:
    s = re.sub(r"\s+", " ", subj.strip().lower())
    p = pred.strip().lower().replace("-", "_")
    o = re.sub(r"^(?:a|an|the)\s+", "", obj.strip().lower())
    o = re.sub(r"\s+", " ", o).strip(" .,!?")
    return (s, p, o)


def _is_invalid_fact(subj: str, pred: str, obj: str) -> bool:
    if not subj.strip() or not pred.strip() or not obj.strip():
        return True
    if pred.strip().lower() == "has_attribute":
        return True
    if subj.strip().lower() in _BAD_SUBJECTS or obj.strip().lower() in _BAD_OBJECTS:
        return True
    if "?" in subj or "?" in obj:
        return True
    return False


def evaluate_extractor_on_gold(
    extractor: Any,
    extractor_name: str,
    gold_path: Path = DEFAULT_GOLD_PATH,
) -> dict[str, Any]:
    """Evaluate an extractor against manually verified gold triples."""
    with gold_path.open("r", encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]

    tp = 0
    fp = 0
    fn = 0
    exact_case_matches = 0

    ent_tp = 0
    ent_fp = 0
    ent_fn = 0

    pred_correct = 0
    pred_total = 0

    total_emitted = 0
    invalid_emitted = 0
    unsupported_emitted = 0

    for case in cases:
        src = Source(
            name=f"gold:{case['id']}",
            type=SourceType.USER,
            timestamp=case["timestamp"],
        )
        facts = extractor.extract(
            case["text"],
            source=src,
            reference_date=src.timestamp,
            extra_context={"speaker": case["speaker"]},
        )

        pred_triples = {_norm_triple(f.subject, f.predicate, f.object) for f in facts}
        gold_triples = {_norm_triple(s, p, o) for s, p, o in case["gold_triples"]}

        total_emitted += len(facts)
        for f in facts:
            if _is_invalid_fact(f.subject, f.predicate, f.object):
                invalid_emitted += 1
            if _norm_triple(f.subject, f.predicate, f.object) not in gold_triples:
                unsupported_emitted += 1

        matched = pred_triples & gold_triples
        tp += len(matched)
        fp += len(pred_triples - gold_triples)
        fn += len(gold_triples - pred_triples)
        if pred_triples == gold_triples:
            exact_case_matches += 1

        # Entity extraction (subjects + objects)
        pred_ents = {t[0] for t in pred_triples} | {t[2] for t in pred_triples}
        gold_ents = {t[0] for t in gold_triples} | {t[2] for t in gold_triples}
        ent_tp += len(pred_ents & gold_ents)
        ent_fp += len(pred_ents - gold_ents)
        ent_fn += len(gold_ents - pred_ents)

        # Predicate classification accuracy on gold triples whose subject was matched
        for gs, gp, _go in gold_triples:
            subj_preds = [p for s, p, _ in pred_triples if s == gs]
            if subj_preds:
                pred_total += 1
                if gp in subj_preds:
                    pred_correct += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    ent_p = ent_tp / max(1, ent_tp + ent_fp)
    ent_r = ent_tp / max(1, ent_tp + ent_fn)
    ent_f1 = (2 * ent_p * ent_r / (ent_p + ent_r)) if (ent_p + ent_r) else 0.0

    return {
        "extractor": extractor_name,
        "dataset": "curated_gold",
        "num_cases": len(cases),
        "gold_triples": tp + fn,
        "predicted_triples": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_case_match": round(exact_case_matches / max(1, len(cases)), 4),
        "entity_precision": round(ent_p, 4),
        "entity_recall": round(ent_r, 4),
        "entity_f1": round(ent_f1, 4),
        "predicate_accuracy": round(pred_correct / max(1, pred_total), 4),
        "invalid_fact_rate": round(invalid_emitted / max(1, total_emitted), 4) if total_emitted else 0.0,
        "unsupported_fact_rate": round(unsupported_emitted / max(1, total_emitted), 4) if total_emitted else 0.0,
    }


def evaluate_extractor_on_locomo_split(
    extractor: Any,
    extractor_name: str,
    split_name: str = "test",
) -> dict[str, Any]:
    """Measure turn coverage, invalid rate, and QA-evidence dialogue coverage on a LoCoMo split."""
    convs = load_split_conversations(split_name)
    total_turns = 0
    turns_with_facts = 0
    total_facts = 0
    invalid_facts = 0
    evidence_dids_total = 0
    evidence_dids_covered = 0

    for conv in convs:
        extracted_dids: set[str] = set()
        for turn in conv.turns:
            total_turns += 1
            src = Source(
                name=f"locomo:{conv.conversation_id}:{turn.session_id}:{turn.dialogue_id}",
                type=SourceType.FORUM,
                timestamp=turn.session_timestamp,
            )
            facts = extractor.extract(
                f"{turn.speaker}: {turn.text}",
                source=src,
                reference_date=turn.session_timestamp,
                extra_context={"speaker": turn.speaker},
            )
            if facts:
                turns_with_facts += 1
                extracted_dids.add(turn.dialogue_id)
                total_facts += len(facts)
                for f in facts:
                    if _is_invalid_fact(f.subject, f.predicate, f.object):
                        invalid_facts += 1

        for qa in conv.qa_items:
            if qa.category == 5 or not qa.evidence:
                continue
            for ev_id in qa.evidence:
                evidence_dids_total += 1
                if ev_id in extracted_dids:
                    evidence_dids_covered += 1

    return {
        "extractor": extractor_name,
        "split": split_name,
        "conversations": len(convs),
        "total_turns": total_turns,
        "turns_with_facts": turns_with_facts,
        "turn_coverage": round(turns_with_facts / max(1, total_turns), 4),
        "total_facts": total_facts,
        "invalid_fact_rate": round(invalid_facts / max(1, total_facts), 4) if total_facts else 0.0,
        "qa_evidence_turn_coverage": round(evidence_dids_covered / max(1, evidence_dids_total), 4),
    }


def run_extraction_evaluation(split_name: str = "test") -> dict[str, Any]:
    """Run BaselineRuleExtractor, RuleExtractor, and HybridExtractor on gold + LoCoMo split."""
    extractors = [
        ("BaselineRuleExtractor", BaselineRuleExtractor()),
        ("RuleExtractor", RuleExtractor()),
        ("HybridExtractor", HybridExtractor()),
    ]
    gold_results = [evaluate_extractor_on_gold(ext, name) for name, ext in extractors]
    locomo_results = [
        evaluate_extractor_on_locomo_split(ext, name, split_name=split_name)
        for name, ext in extractors
    ]
    return {
        "gold_benchmark": gold_results,
        "locomo_proxy": locomo_results,
    }


if __name__ == "__main__":
    print(json.dumps(run_extraction_evaluation("val"), indent=2))
