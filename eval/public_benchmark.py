"""Optional adapter for external LongMemEval or LoCoMo datasets under data/external/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from memorymesh import MemoryMesh, SourceType

EXTERNAL_DIR = Path(__file__).resolve().parent.parent / "data" / "external"


def run_public_benchmarks(external_dir: Path = EXTERNAL_DIR) -> dict[str, Any]:
    """Evaluate LongMemEval / LoCoMo knowledge-update cases if locally present.

    Skips gracefully with a clear message when external files are absent.
    """
    if not external_dir.exists():
        print(
            f"[public_benchmark] Skipping external LongMemEval/LoCoMo evaluation "
            f"(directory not found: {external_dir})."
        )
        return {"skipped": True, "reason": "data/external/ not present"}

    candidates = list(external_dir.glob("*.json"))
    if not candidates:
        print(
            f"[public_benchmark] Skipping external evaluation (no JSON files in {external_dir})."
        )
        return {"skipped": True, "reason": "no JSON datasets in data/external/"}

    total = 0
    correct = 0
    loaded_files: list[str] = []

    for path in sorted(candidates):
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            print(f"[public_benchmark] Could not parse {path.name}: {exc}")
            continue

        records = data if isinstance(data, list) else data.get("data", data.get("questions", []))
        if not isinstance(records, list):
            continue
        loaded_files.append(path.name)

        for item in records:
            q_type = str(item.get("question_type", item.get("category", ""))).lower()
            if q_type and "update" not in q_type and "temporal" not in q_type:
                continue
            question = str(item.get("question", ""))
            answer = str(item.get("answer", ""))
            sessions = item.get("haystack_sessions", item.get("sessions", []))
            if not question or not answer or not sessions:
                continue

            mesh = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
            for s_idx, session in enumerate(sessions):
                turns = session if isinstance(session, list) else [session]
                for turn in turns:
                    content = turn.get("content", "") if isinstance(turn, dict) else str(turn)
                    if content:
                        mesh.add_text(
                            content,
                            source=f"session_{s_idx}",
                            source_type=SourceType.USER,
                        )
            res = mesh.query(question)
            total += 1
            if answer.lower() in res.answer.lower():
                correct += 1

    if total == 0:
        print(
            "[public_benchmark] External files found, but no compatible knowledge-update/temporal items matched."
        )
        return {"skipped": True, "files": loaded_files, "reason": "0 compatible records"}

    acc = round(correct / total, 4)
    print(f"[public_benchmark] Evaluated {total} external questions across {loaded_files}: acc={acc:.2%}")
    return {"skipped": False, "files": loaded_files, "total": total, "accuracy": acc}


if __name__ == "__main__":
    run_public_benchmarks()
