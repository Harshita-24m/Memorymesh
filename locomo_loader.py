
"""Load LoCoMo conversation turns into MemoryMesh."""

import json
import re
from pathlib import Path
from dateutil import parser as date_parser

from memorymesh import MemoryMesh, Source, SourceType
from memorymesh.schema import utc_now


def load_locomo(
    mesh: MemoryMesh,
    dataset_path: str = "data/locomo/locomo10.json",
    conversation_ids: list[str] | None = None,
    max_turns: int | None = None,
) -> dict:
    """Ingest conversation turns while preserving source and temporal metadata."""

    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"LoCoMo dataset not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    allowed_ids = set(conversation_ids) if conversation_ids else None

    stats = {
        "conversations_processed": 0,
        "sessions_processed": 0,
        "turns_processed": 0,
        "decisions_generated": 0,
        "facts_added": 0,
        "skipped_turns": 0,
    }

    initial_fact_count = len(mesh.graph.all_facts())

    for sample in dataset:
        conversation_id = sample.get("sample_id", sample.get("id", "unknown"))

        if allowed_ids and conversation_id not in allowed_ids:
            continue

        conversation = sample.get("conversation", {})
        if not isinstance(conversation, dict):
            continue

        session_keys = sorted(
            [
                key for key in conversation
                if re.fullmatch(r"session_\d+", key)
            ],
            key=lambda key: int(key.split("_")[1]),
        )

        if not session_keys:
            continue

        stats["conversations_processed"] += 1

        for session_key in session_keys:
            session_number = session_key.split("_")[1]
            turns = conversation.get(session_key, [])

            date_key = f"{session_key}_date_time"
            date_string = conversation.get(date_key)

            if not date_string:
                raise ValueError(
                    f"Missing session date: {conversation_id}/{session_key}"
                )

            session_timestamp = date_parser.parse(date_string)

            stats["sessions_processed"] += 1

            for turn in turns:
                if max_turns is not None:
                    if stats["turns_processed"] >= max_turns:
                        stats["facts_added"] = (
                            len(mesh.graph.all_facts()) - initial_fact_count
                        )
                        return stats

                text = str(turn.get("text", "")).strip()
                speaker = str(turn.get("speaker", "unknown"))
                dialogue_id = str(turn.get("dia_id", "unknown"))

                if not text:
                    stats["skipped_turns"] += 1
                    continue

                source = Source(
                    name=(
                        f"locomo:{conversation_id}:"
                        f"{session_key}:{dialogue_id}"
                    ),
                    type=SourceType.FORUM,
                    timestamp=session_timestamp,
                )

                context = {
                    "dataset": "locomo",
                    "conversation_id": conversation_id,
                    "session_id": session_key,
                    "speaker": speaker,
                    "dialogue_id": dialogue_id,
                }

                decisions = mesh.add_text(
                    text=f"{speaker}: {text}",
                    source=source,
                    timestamp=session_timestamp,
                    recorded_at=utc_now(),
                    reference_date=session_timestamp,
                    confidence=0.75,
                    context=context,
                )

                stats["turns_processed"] += 1
                stats["decisions_generated"] += len(decisions)

        # One conversation completed

    stats["facts_added"] = (
        len(mesh.graph.all_facts()) - initial_fact_count
    )

    return stats
