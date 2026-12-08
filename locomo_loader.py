"""Robust LoCoMo dataset loader, validator, QA separator, and ingestion reporter."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from dateutil import parser as date_parser

from memorymesh import MemoryMesh, Source, SourceType
from memorymesh.schema import DecisionAction, ensure_utc, utc_now

logger = logging.getLogger(__name__)

_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")


@dataclass
class LoCoMoTurn:
    """Validated single dialogue turn from a LoCoMo session."""

    conversation_id: str
    session_id: str
    session_number: int
    session_timestamp: datetime
    dialogue_id: str
    speaker: str
    text: str


@dataclass
class LoCoMoQAItem:
    """Separate QA evaluation record (never ingested into memory)."""

    conversation_id: str
    question: str
    answer: Optional[str]
    adversarial_answer: Optional[str]
    category: int
    evidence: list[str] = field(default_factory=list)


@dataclass
class LoCoMoConversation:
    """Validated LoCoMo conversation with separated turns and QA items."""

    conversation_id: str
    speaker_a: str
    speaker_b: str
    session_count: int
    turns: list[LoCoMoTurn]
    qa_items: list[LoCoMoQAItem]
    skipped_turns: list[dict[str, str]] = field(default_factory=list)


def load_locomo_dataset(
    dataset_path: str | Path = "data/locomo/locomo10.json",
    conversation_ids: Optional[list[str]] = None,
) -> list[LoCoMoConversation]:
    """Load and validate LoCoMo conversations, keeping dialogue turns separate from QA/evidence."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"LoCoMo dataset not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw_dataset = json.load(fh)

    if not isinstance(raw_dataset, list):
        raise ValueError(f"Expected list of conversations in {path}, got {type(raw_dataset).__name__}")

    allowed_ids = set(conversation_ids) if conversation_ids else None
    conversations: list[LoCoMoConversation] = []
    seen_ids: set[str] = set()

    for idx, sample in enumerate(raw_dataset):
        if not isinstance(sample, dict):
            raise ValueError(f"Malformed conversation record at index {idx}: expected dict")

        conv_id = str(sample.get("sample_id", sample.get("id", ""))).strip()
        if not conv_id:
            raise ValueError(f"Missing conversation sample_id at index {idx}")
        if conv_id in seen_ids:
            raise ValueError(f"Duplicate conversation ID '{conv_id}' in {path}")
        seen_ids.add(conv_id)

        if allowed_ids is not None and conv_id not in allowed_ids:
            continue

        conv_obj = sample.get("conversation")
        if not isinstance(conv_obj, dict):
            raise ValueError(f"Malformed 'conversation' object in '{conv_id}'")

        speaker_a = str(conv_obj.get("speaker_a", "")).strip() or "Speaker A"
        speaker_b = str(conv_obj.get("speaker_b", "")).strip() or "Speaker B"

        session_keys = sorted(
            [k for k in conv_obj if _SESSION_KEY_RE.fullmatch(k)],
            key=lambda k: int(k.split("_")[1]),
        )
        if not session_keys:
            raise ValueError(f"No session_<N> arrays found in '{conv_id}'")

        turns: list[LoCoMoTurn] = []
        skipped: list[dict[str, str]] = []

        for sk in session_keys:
            sess_num = int(sk.split("_")[1])
            date_key = f"{sk}_date_time"
            date_str = conv_obj.get(date_key)
            if not date_str or not isinstance(date_str, str):
                raise ValueError(f"Missing session date '{date_key}' in '{conv_id}'")
            try:
                sess_ts = ensure_utc(date_parser.parse(date_str))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid session date '{date_str}' at {conv_id}/{sk}: {exc}") from exc
            if sess_ts is None:
                raise ValueError(f"Parsed None timestamp for {conv_id}/{sk}")

            raw_turns = conv_obj.get(sk)
            if not isinstance(raw_turns, list):
                raise ValueError(f"Malformed turn list at {conv_id}/{sk}")

            for t_idx, turn in enumerate(raw_turns):
                if not isinstance(turn, dict):
                    skipped.append({
                        "conversation_id": conv_id,
                        "session_id": sk,
                        "dialogue_id": f"idx:{t_idx}",
                        "reason": "malformed_turn_not_dict",
                    })
                    continue

                dia_id = str(turn.get("dia_id", "")).strip()
                speaker = str(turn.get("speaker", "")).strip()
                text = str(turn.get("text", "")).strip()

                if not dia_id:
                    skipped.append({
                        "conversation_id": conv_id,
                        "session_id": sk,
                        "dialogue_id": f"idx:{t_idx}",
                        "reason": "missing_dialogue_id",
                    })
                    continue
                if not speaker:
                    skipped.append({
                        "conversation_id": conv_id,
                        "session_id": sk,
                        "dialogue_id": dia_id,
                        "reason": "missing_speaker",
                    })
                    continue
                if not text:
                    skipped.append({
                        "conversation_id": conv_id,
                        "session_id": sk,
                        "dialogue_id": dia_id,
                        "reason": "empty_text",
                    })
                    continue

                turns.append(
                    LoCoMoTurn(
                        conversation_id=conv_id,
                        session_id=sk,
                        session_number=sess_num,
                        session_timestamp=sess_ts,
                        dialogue_id=dia_id,
                        speaker=speaker,
                        text=text,
                    )
                )

        # Keep QA items strictly separate from turns
        qa_items: list[LoCoMoQAItem] = []
        for q_raw in sample.get("qa", []):
            if not isinstance(q_raw, dict):
                continue
            q_text = str(q_raw.get("question", "")).strip()
            if not q_text:
                continue
            raw_ans = q_raw.get("answer")
            ans_str = str(raw_ans).strip() if raw_ans is not None else None
            raw_adv = q_raw.get("adversarial_answer")
            adv_str = str(raw_adv).strip() if raw_adv is not None else None
            ev = [str(e).strip() for e in (q_raw.get("evidence") or []) if str(e).strip()]
            qa_items.append(
                LoCoMoQAItem(
                    conversation_id=conv_id,
                    question=q_text,
                    answer=ans_str,
                    adversarial_answer=adv_str,
                    category=int(q_raw.get("category", 0)),
                    evidence=ev,
                )
            )

        conversations.append(
            LoCoMoConversation(
                conversation_id=conv_id,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                session_count=len(session_keys),
                turns=turns,
                qa_items=qa_items,
                skipped_turns=skipped,
            )
        )

    if allowed_ids is not None:
        missing = sorted(allowed_ids - {c.conversation_id for c in conversations})
        if missing:
            raise ValueError(f"Requested conversation_ids not found in {path}: {missing}")

    return conversations


def load_locomo(
    mesh: MemoryMesh,
    dataset_path: str | Path = "data/locomo/locomo10.json",
    conversation_ids: Optional[list[str]] = None,
    max_turns: Optional[int] = None,
) -> dict[str, Any]:
    """Ingest LoCoMo dialogue turns into MemoryMesh and return a detailed ingestion report."""
    conversations = load_locomo_dataset(
        dataset_path=dataset_path,
        conversation_ids=conversation_ids,
    )

    initial_fact_count = len(mesh.graph.all_facts())
    pred_counts: Counter[str] = Counter()
    speaker_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()

    total_sessions = 0
    total_dialogue_turns = 0
    valid_turns = 0
    turns_with_facts = 0
    extraction_failures = 0
    duplicate_facts = 0
    decisions_generated = 0
    extracted_facts_total = 0

    stop_early = False
    for conv in conversations:
        total_sessions += conv.session_count
        total_dialogue_turns += len(conv.turns) + len(conv.skipped_turns)
        for sk_item in conv.skipped_turns:
            skip_reasons[sk_item["reason"]] += 1

        for turn in conv.turns:
            if max_turns is not None and valid_turns >= max_turns:
                stop_early = True
                break

            valid_turns += 1
            source = Source(
                name=f"locomo:{turn.conversation_id}:{turn.session_id}:{turn.dialogue_id}",
                type=SourceType.FORUM,
                timestamp=turn.session_timestamp,
            )
            context = {
                "conversation_id": turn.conversation_id,
            }
            metadata = {
                "dataset": "locomo",
                "conversation_id": turn.conversation_id,
                "session_id": turn.session_id,
                "speaker": turn.speaker,
                "dialogue_id": turn.dialogue_id,
            }

            try:
                decisions = mesh.add_text(
                    text=f"{turn.speaker}: {turn.text}",
                    source=source,
                    timestamp=turn.session_timestamp,
                    recorded_at=utc_now(),
                    reference_date=turn.session_timestamp,
                    confidence=0.75,
                    context=context,
                    metadata=metadata,
                )
            except Exception as exc:
                logger.warning(
                    "Extraction failed at %s/%s/%s: %s",
                    turn.conversation_id,
                    turn.session_id,
                    turn.dialogue_id,
                    exc,
                )
                extraction_failures += 1
                continue

            decisions_generated += len(decisions)
            if decisions:
                turns_with_facts += 1

            for dec in decisions:
                decision_counts[dec.action.value] += 1
                if dec.action == DecisionAction.MERGE:
                    duplicate_facts += 1
                else:
                    extracted_facts_total += 1
                fact = mesh.graph.get_fact(dec.fact_id)
                if fact is not None and dec.action != DecisionAction.MERGE:
                    pred_counts[fact.predicate] += 1
                    speaker_counts[fact.metadata.get("speaker", turn.speaker)] += 1

        if stop_early:
            break

    facts_added = len(mesh.graph.all_facts()) - initial_fact_count
    skipped_turns_total = sum(skip_reasons.values())
    coverage = round(turns_with_facts / max(1, valid_turns), 4)

    return {
        "total_conversations": len(conversations),
        "conversations_processed": len(conversations),
        "total_sessions": total_sessions,
        "sessions_processed": total_sessions,
        "total_dialogue_turns": total_dialogue_turns,
        "valid_turns": valid_turns,
        "turns_processed": valid_turns,
        "skipped_turns": skipped_turns_total,
        "skipped_reasons": dict(skip_reasons),
        "turns_with_facts": turns_with_facts,
        "extracted_facts": extracted_facts_total,
        "facts_added": facts_added,
        "decisions_generated": decisions_generated,
        "extraction_failures": extraction_failures,
        "duplicate_facts": duplicate_facts,
        "facts_by_predicate": dict(pred_counts.most_common()),
        "facts_by_speaker": dict(speaker_counts.most_common()),
        "decisions_by_action": dict(decision_counts),
        "extraction_coverage": coverage,
    }


def format_ingestion_report(stats: dict[str, Any]) -> str:
    """Format a human-readable Markdown summary of LoCoMo ingestion statistics."""
    lines = [
        "# LoCoMo Ingestion Report",
        "",
        f"- **Total conversations**: {stats['total_conversations']}",
        f"- **Total sessions**: {stats['total_sessions']}",
        f"- **Total dialogue turns**: {stats['total_dialogue_turns']}",
        f"- **Valid turns**: {stats['valid_turns']}",
        f"- **Skipped turns**: {stats['skipped_turns']} ({stats['skipped_reasons'] or 'none'})",
        f"- **Turns with extracted facts**: {stats['turns_with_facts']}",
        f"- **Extraction coverage**: {stats['extraction_coverage']:.1%}",
        f"- **Extracted facts (stored)**: {stats['facts_added']}",
        f"- **Duplicate facts (MERGED)**: {stats['duplicate_facts']}",
        f"- **Extraction failures**: {stats['extraction_failures']}",
        "",
        "## Decisions by Action",
        "",
    ]
    for act, cnt in stats.get("decisions_by_action", {}).items():
        lines.append(f"- `{act}`: {cnt}")
    lines.extend(["", "## Facts by Predicate", ""])
    for pred, cnt in stats.get("facts_by_predicate", {}).items():
        lines.append(f"- `{pred}`: {cnt}")
    lines.extend(["", "## Facts by Speaker", ""])
    for spk, cnt in stats.get("facts_by_speaker", {}).items():
        lines.append(f"- {spk}: {cnt}")
    return "\n".join(lines) + "\n"
