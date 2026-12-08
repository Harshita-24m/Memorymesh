"""Leakage-safe conversation-level dataset splitting utilities for LoCoMo."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from locomo_loader import LoCoMoConversation, load_locomo_dataset

DEFAULT_SEED = 99
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "locomo" / "locomo10.json"


def compute_locomo_splits(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Deterministically split LoCoMo conversations into train / val / test.

    Guarantees:
    - Conversation-level isolation (all sessions, turns, and QA for a conversation
      remain in a single split).
    - Fixed random seed for reproducibility.
    """
    with Path(dataset_path).open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    conv_ids = sorted(str(item["sample_id"]) for item in raw)
    rng = random.Random(seed)
    rng.shuffle(conv_ids)

    n = len(conv_ids)
    if n < 5:
        raise ValueError(f"Insufficient conversations ({n}) for train/val/test split.")
    n_train = max(1, round(n * 0.4))
    n_val = max(1, round(n * 0.2))
    train_ids = conv_ids[:n_train]
    val_ids = conv_ids[n_train : n_train + n_val]
    test_ids = conv_ids[n_train + n_val :]
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def load_split_conversations(
    split_name: str,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    seed: int = DEFAULT_SEED,
) -> list[LoCoMoConversation]:
    """Load validated LoCoMoConversation objects for 'train', 'val', or 'test'."""
    splits = compute_locomo_splits(dataset_path=dataset_path, seed=seed)
    if split_name not in splits:
        raise ValueError(f"Unknown split '{split_name}'. Expected one of {list(splits)}")
    return load_locomo_dataset(dataset_path=dataset_path, conversation_ids=splits[split_name])


def summarize_splits(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Return turn, session, and QA counts per split for leakage verification."""
    splits = compute_locomo_splits(dataset_path=dataset_path, seed=seed)
    summary: dict[str, Any] = {"seed": seed, "splits": {}}
    for name, ids in splits.items():
        convs = load_locomo_dataset(dataset_path=dataset_path, conversation_ids=ids)
        summary["splits"][name] = {
            "conversation_ids": ids,
            "conversations": len(convs),
            "sessions": sum(c.session_count for c in convs),
            "turns": sum(len(c.turns) for c in convs),
            "qa_total": sum(len(c.qa_items) for c in convs),
        }
    return summary
